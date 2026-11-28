"""Paired inference over seeds: permutation test, Holm, bootstrap intervals and rank tests.

The seed is the unit of analysis: every function takes one value per seed (a paired
difference ``d_s``, or one row of ordered levels per seed for Page's test). Random choices
are keyed draws, so every result is a pure function of its values, the comparison ID and
the analysis seed:

- sign flips use stream ``perm.signflip``, entity = comparison ID, root = analysis seed,
  ``generator(key).integers(0, 2, size=(B, S))``; a 1 flips that seed's sign;
- bootstrap resamples use the registered ``boot.resample`` stream with the same key as the
  percentile bootstrap of ``fairdr.metrics.stats``, ``generator(key).integers(0, S,
  size=(B, S))``, so the first 10,000 rows are that bootstrap's rows.

Ties rule: when every ``d_s`` is 0 the comparison is reported as identical and not tested.
Order statistics use the nearest rank, as everywhere in the metrics.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import permutations, product
from statistics import NormalDist

import numpy as np

from fairdr.metrics.stats import STREAM as RESAMPLE_STREAM
from fairdr.metrics.stats import mean, sample_sd, scaled, squared_deviations
from fairdr.rng import DrawKey, generator

FLIP_STREAM = "perm.signflip"
FLIPS = 100_000
"""Sign flips for the permutation test when exact enumeration is larger."""
RESAMPLES_95 = 10_000
RESAMPLES_ADJUSTED = 50_000
"""Bootstrap resamples for a 95 percent interval and for a multiplicity-adjusted one."""
_NORMAL = NormalDist()


def _check(values: Sequence[Fraction], minimum: int = 2) -> None:
    if len(values) < minimum:
        raise ValueError(f"Need at least {minimum} seed values")


def _rank(count: int, fraction: float) -> int:
    """Zero-based index of the nearest-rank ``fraction`` quantile of ``count`` values."""
    return min(count, max(1, math.ceil(fraction * count))) - 1


# --- Student t quantiles -------------------------------------------------------------------


def _beta_fraction(a: float, b: float, x: float) -> float:
    """Continued fraction of the regularized incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 400):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            result *= c * d
        if abs(c * d - 1.0) < 1e-15:
            break
    return result


def _incomplete_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_fraction(a, b, x) / a
    return 1.0 - front * _beta_fraction(b, a, 1.0 - x) / b


def _t_upper_tail(t: float, df: int) -> float:
    """``P(T > t)`` for ``t >= 0``, accurate in the far tail."""
    return 0.5 * _incomplete_beta(df / 2.0, 0.5, df / (df + t * t))


def _t_centre(t: float, df: int) -> float:
    """``P(0 < T <= t)`` for ``t >= 0``, accurate near the centre."""
    return 0.5 * _incomplete_beta(0.5, df / 2.0, t * t / (df + t * t))


def student_t_cdf(t: float, df: int) -> float:
    """Student t distribution function with ``df`` degrees of freedom."""
    if df < 1:
        raise ValueError("Degrees of freedom must be positive")
    tail = _t_upper_tail(abs(t), df)
    return 1.0 - tail if t >= 0 else tail


def student_t_quantile(p: float, df: int) -> float:
    """The ``p`` quantile of Student's t, by bisection to machine precision.

    Above the median the search matches ``p - 1/2`` against ``P(0 < T <= t)`` when ``p`` is
    below 3/4 and ``1 - p`` against ``P(T > t)`` otherwise, so neither end loses digits.
    """
    if df < 1:
        raise ValueError("Degrees of freedom must be positive")
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_quantile(1.0 - p, df)
    centre = p < 0.75
    target = p - 0.5 if centre else 1.0 - p

    def below(t: float) -> bool:
        """True while ``t`` is below the quantile."""
        return _t_centre(t, df) < target if centre else _t_upper_tail(t, df) > target

    low, high = 0.0, 1.0
    while below(high):
        high *= 2.0
    for _ in range(400):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if below(middle):
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


# --- Intervals -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interval:
    """A two-sided ``1 - alpha`` interval for the mean of ``n`` seed values.

    ``lower`` and ``upper`` are ``None`` when the method is undefined for these values, for
    example BCa when the estimate lies outside every resample.
    """

    method: str
    estimate: Fraction
    lower: float | None
    upper: float | None
    alpha: Fraction
    n: int
    resamples: int = 0


def t_interval(values: Sequence[Fraction], *, alpha: Fraction = Fraction(1, 20)) -> Interval:
    """``mean -/+ t(1 - alpha/2, n - 1) * sd / sqrt(n)``, at any level."""
    _check(values)
    centre = mean(values)
    half = student_t_quantile(1 - float(alpha) / 2, len(values) - 1) * (
        sample_sd(values) / math.sqrt(len(values))
    )
    return Interval("t", centre, float(centre) - half, float(centre) + half, alpha, len(values))


def _resample_means(
    values: Sequence[Fraction], comparison_id: str, analysis_seed: int, resamples: int
) -> tuple[np.ndarray, np.ndarray]:
    data = np.array([float(value) for value in values])
    rows = generator(DrawKey(analysis_seed, RESAMPLE_STREAM, comparison_id, 0)).integers(
        0, len(values), size=(resamples, len(values))
    )
    return data, data[rows]


def bca_interval(
    values: Sequence[Fraction],
    *,
    comparison_id: str,
    analysis_seed: int = 0,
    alpha: Fraction = Fraction(1, 20),
    resamples: int = RESAMPLES_95,
) -> Interval:
    """Bias-corrected and accelerated bootstrap interval of the mean (Efron 1987).

    ``z0`` is the normal quantile of the share of resample means below the estimate, ties
    counted half; the acceleration comes from the jackknife. The bounds are nearest-rank
    order statistics at the adjusted levels.
    """
    _check(values)
    count = len(values)
    data, sample = _resample_means(values, comparison_id, analysis_seed, resamples)
    means = np.sort(sample.mean(axis=1))
    estimate = mean(values)
    centre = float(estimate)
    below = int(np.count_nonzero(means < centre))
    at_or_below = int(np.count_nonzero(means <= centre))
    share = (below + at_or_below) / (2 * resamples)
    if not 0.0 < share < 1.0:
        return Interval("bca", estimate, None, None, alpha, count, resamples)
    z0 = _NORMAL.inv_cdf(share)
    total = math.fsum(data.tolist())
    jackknife = [(total - value) / (count - 1) for value in data.tolist()]
    centre_jack = math.fsum(jackknife) / count
    spread = math.fsum((centre_jack - value) ** 2 for value in jackknife)
    accel = (
        math.fsum((centre_jack - value) ** 3 for value in jackknife) / (6.0 * spread**1.5)
        if spread > 0
        else 0.0
    )
    bounds: list[float] = []
    for level in (float(alpha) / 2, 1.0 - float(alpha) / 2):
        z = z0 + _NORMAL.inv_cdf(level)
        bounds.append(_NORMAL.cdf(z0 + z / (1.0 - accel * z)))
    return Interval(
        "bca",
        estimate,
        float(means[_rank(resamples, bounds[0])]),
        float(means[_rank(resamples, bounds[1])]),
        alpha,
        count,
        resamples,
    )


def bootstrap_t_interval(
    values: Sequence[Fraction],
    *,
    comparison_id: str,
    analysis_seed: int = 0,
    alpha: Fraction = Fraction(1, 20),
    resamples: int = RESAMPLES_95,
) -> Interval:
    """Studentized (bootstrap-t) interval of the mean.

    Each resample gives ``t* = (mean* - mean) / (sd* / sqrt(n))``; the interval is
    ``[mean - t*_(1-alpha/2) se, mean - t*_(alpha/2) se]``. A resample that repeats one
    value has ``sd* = 0`` exactly and ``t*`` of plus or minus infinity, or 0 when that value
    is the estimate. A bound that needs an infinite ``t*`` is undefined (``None``): with
    many tied values the studentized resamples cannot bound the mean on that side.
    """
    _check(values)
    count = len(values)
    data, sample = _resample_means(values, comparison_id, analysis_seed, resamples)
    estimate = mean(values)
    centre = float(estimate)
    se = float(np.std(data, ddof=1)) / math.sqrt(count)
    if se == 0:
        return Interval("bootstrap-t", estimate, centre, centre, alpha, count, resamples)
    offset = sample.mean(axis=1) - centre
    constant = sample.max(axis=1) == sample.min(axis=1)
    sample_se = np.where(constant, 1.0, sample.std(axis=1, ddof=1) / math.sqrt(count))
    studentized = np.where(
        constant,
        np.where(sample[:, 0] == centre, 0.0, np.copysign(np.inf, sample[:, 0] - centre)),
        offset / sample_se,
    )
    ordered = np.sort(studentized)
    upper_t = float(ordered[_rank(resamples, 1.0 - float(alpha) / 2)])
    lower_t = float(ordered[_rank(resamples, float(alpha) / 2)])
    return Interval(
        "bootstrap-t",
        estimate,
        centre - upper_t * se if math.isfinite(upper_t) else None,
        centre - lower_t * se if math.isfinite(lower_t) else None,
        alpha,
        count,
        resamples,
    )


# --- Sign-flip permutation test -----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PermutationTest:
    """Two-sided paired sign-flip test with the studentized statistic.

    ``exact`` is true when all ``2^n`` sign patterns were enumerated (``p = c / 2^n``);
    otherwise ``p = (1 + c) / (B + 1)`` over ``B`` keyed random flips. ``c`` counts the
    patterns whose statistic is at least as extreme as the observed one, ties included.
    """

    statistic: float
    p_value: Fraction
    flips: int
    exact: bool


def _t_statistic(values: Sequence[Fraction]) -> float:
    centre = mean(values)
    exact = squared_deviations(values)
    if exact is None:
        spread = sum((value - centre) ** 2 for value in values)
        spread_float = float(spread)
    else:
        spread, denominator = exact  # the sum of squares is spread / denominator
        spread_float = spread / denominator
    if spread == 0:
        return 0.0 if centre == 0 else math.copysign(math.inf, centre)
    return float(centre) / math.sqrt(spread_float / (len(values) - 1) / len(values))


def sign_flip_test(
    diffs: Sequence[Fraction],
    *,
    comparison_id: str,
    analysis_seed: int = 0,
    flips: int = FLIPS,
) -> PermutationTest:
    """Paired sign-flip permutation test of a zero mean (Chung and Romano's studentized form).

    The sum of squares is the same under every sign pattern, so ``|t|`` is an increasing
    function of ``|sum of signed d|`` and the test is decided on that sum exactly: candidate
    ties found in floating point are re-checked with exact fractions.
    """
    _check(diffs)
    if type(flips) is not int or flips < 1:
        raise ValueError("flips must be a positive integer")
    count = len(diffs)
    rational = scaled(diffs)
    if rational is None:
        exact_values: Sequence[Fraction | int] = diffs
        observed: Fraction | int = abs(sum(diffs, Fraction(0)))
        observed_float = float(observed)
    else:
        # Ties are decided on the integers over the common denominator: the same comparisons.
        exact_values, common = rational
        observed = abs(sum(exact_values))
        observed_float = observed / common
    data = np.array([float(value) for value in diffs])
    scale = math.fsum(abs(value) for value in data.tolist()) or 1.0
    exact = 2**count <= flips
    if exact:
        signs = np.array(list(product((1, -1), repeat=count)), dtype=np.int64)
    else:
        bits = generator(DrawKey(analysis_seed, FLIP_STREAM, comparison_id, 0)).integers(
            0, 2, size=(flips, count)
        )
        signs = 1 - 2 * bits
    sums = np.abs((signs * data).sum(axis=1))
    margin = 1e-9 * scale
    above = sums > observed_float + margin
    near = np.flatnonzero(np.abs(sums - observed_float) <= margin)
    extreme = int(np.count_nonzero(above))
    for row in near.tolist():
        signed = sum(
            (value if sign > 0 else -value)
            for value, sign in zip(exact_values, signs[row].tolist(), strict=True)
        )
        extreme += abs(signed) >= observed
    if exact:
        p_value = Fraction(extreme, 2**count)
    else:
        p_value = Fraction(1 + extreme, flips + 1)
    return PermutationTest(_t_statistic(diffs), p_value, len(signs), exact)


# --- Holm ------------------------------------------------------------------------------------


def holm(p_values: Mapping[str, Fraction]) -> dict[str, Fraction]:
    """Holm's step-down adjusted p-values: ``max over k <= i of min(1, (m - k + 1) p_(k))``.

    Ties in p are ordered by name, which does not change the adjusted values.
    """
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    count = len(ordered)
    adjusted: dict[str, Fraction] = {}
    running = Fraction(0)
    for index, (name, value) in enumerate(ordered):
        running = max(running, min(Fraction(1), (count - index) * Fraction(value)))
        adjusted[name] = running
    return adjusted


# --- Wilcoxon signed-rank (Pratt) and Hodges-Lehmann -----------------------------------------


def average_ranks(values: Sequence[Fraction]) -> list[Fraction]:
    """Ranks 1..n with ties given their average rank."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks: list[Fraction] = [Fraction(0)] * len(values)
    start = 0
    while start < len(order):
        stop = start
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[start]]:
            stop += 1
        for position in range(start, stop + 1):
            ranks[order[position]] = Fraction(start + stop + 2, 2)
        start = stop + 1
    return ranks


def hodges_lehmann(diffs: Sequence[Fraction]) -> Fraction:
    """The one-sample Hodges-Lehmann estimate: the median of the Walsh averages, i <= j."""
    _check(diffs, 1)
    rational = scaled(diffs) if all(isinstance(value, Fraction) for value in diffs) else None
    if rational is not None:
        # Walsh sums of the integers over the common denominator c sort as the averages
        # do; the average of a sum w is w / (2c). (Plain int values keep the generic path,
        # where an int pair averages to a float.)
        numerators, common = rational
        sums = sorted(
            numerators[i] + numerators[j]
            for i in range(len(numerators))
            for j in range(i, len(numerators))
        )
        half = len(sums) // 2
        if len(sums) % 2:
            return Fraction(sums[half], 2 * common)
        return Fraction(sums[half - 1] + sums[half], 4 * common)
    walsh = sorted(
        (diffs[i] + diffs[j]) / 2 for i in range(len(diffs)) for j in range(i, len(diffs))
    )
    middle = len(walsh) // 2
    return walsh[middle] if len(walsh) % 2 else (walsh[middle - 1] + walsh[middle]) / 2


@dataclass(frozen=True, slots=True)
class Wilcoxon:
    """Two-sided Wilcoxon signed-rank test with Pratt's treatment of zero differences.

    ``r_plus`` and ``r_minus`` sum the ranks of positive and negative differences, the
    zeros taking part in the ranking only. ``method`` is ``exact`` (no zeros or ties,
    n <= 50), ``permutation`` (zeros or ties, n <= 13: all sign patterns) or
    ``asymptotic`` (normal, Pratt-adjusted mean and variance, tie-corrected, no continuity
    correction), as SciPy's ``wilcoxon(zero_method="pratt")`` chooses them.
    """

    r_plus: Fraction
    r_minus: Fraction
    zeros: int
    p_value: float
    method: str
    hodges_lehmann: Fraction


def _signed_rank_counts(count: int) -> list[int]:
    """Number of sign patterns of ranks 1..count with each value of the positive-rank sum."""
    counts = [1] + [0] * (count * (count + 1) // 2)
    for rank in range(1, count + 1):
        for total in range(len(counts) - 1, rank - 1, -1):
            counts[total] += counts[total - rank]
    return counts


def wilcoxon_pratt(diffs: Sequence[Fraction]) -> Wilcoxon:
    _check(diffs, 1)
    count = len(diffs)
    ranks = average_ranks([abs(value) for value in diffs])
    r_plus = sum((r for r, d in zip(ranks, diffs, strict=True) if d > 0), Fraction(0))
    r_minus = sum((r for r, d in zip(ranks, diffs, strict=True) if d < 0), Fraction(0))
    zeros = sum(1 for value in diffs if value == 0)
    magnitudes = [abs(value) for value in diffs if value != 0]
    tied = len(set(magnitudes)) != len(magnitudes)
    if zeros == count:
        return Wilcoxon(r_plus, r_minus, zeros, 1.0, "identical", Fraction(0))
    if not tied and zeros == 0 and count <= 50:
        counts = _signed_rank_counts(count)
        statistic = int(r_plus)
        lower = sum(counts[: statistic + 1])
        upper = sum(counts[statistic:])
        p_value = min(1.0, 2 * min(lower, upper) / 2**count)
        method = "exact"
    elif count <= 13:
        observed = r_plus
        less = greater = 0
        for signs in product((1, -1), repeat=count):
            total = sum(
                (r for r, d, s in zip(ranks, diffs, signs, strict=True) if d * s > 0),
                Fraction(0),
            )
            less += total <= observed
            greater += total >= observed
        p_value = min(1.0, 2 * min(less, greater) / 2**count)
        method = "permutation"
    else:
        centre = Fraction(count * (count + 1), 4) - Fraction(zeros * (zeros + 1), 4)
        variance = Fraction(count * (count + 1) * (2 * count + 1)) - zeros * (zeros + 1) * (
            2 * zeros + 1
        )
        groups: dict[Fraction, int] = {}
        for value in magnitudes:
            groups[value] = groups.get(value, 0) + 1
        variance -= Fraction(sum(t**3 - t for t in groups.values()), 2)
        z = float(r_plus - centre) / math.sqrt(float(variance) / 24)
        p_value = 2 * _NORMAL.cdf(-abs(z))
        method = "asymptotic"
    return Wilcoxon(r_plus, r_minus, zeros, p_value, method, hodges_lehmann(diffs))


# --- Page's L ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PageTest:
    """Page's L test for an increasing trend across ordered levels, seeds as blocks.

    ``p_value`` is one-sided, ``P(L >= observed)``: exact by convolution when no block has
    ties and there are at most 8 levels, else the normal approximation. ``against`` is the
    share of seeds whose own rank score is below its null mean (moving against the expected
    order), and ``decreases`` the share of seeds falling at each step to the next level.
    """

    statistic: Fraction
    p_value: float
    method: str
    against: Fraction
    decreases: tuple[Fraction, ...]


def _page_block_counts(levels: int) -> dict[int, int]:
    counts: dict[int, int] = {}
    for order in permutations(range(1, levels + 1)):
        score = sum(position * rank for position, rank in enumerate(order, start=1))
        counts[score] = counts.get(score, 0) + 1
    return counts


def page_trend_test(blocks: Sequence[Sequence[Fraction]]) -> PageTest:
    """``blocks[s][j]`` is seed ``s``'s value at level ``j``, levels in expected order."""
    if len(blocks) < 2 or any(len(row) != len(blocks[0]) for row in blocks):
        raise ValueError("Page's test needs at least two seeds with the same levels")
    levels = len(blocks[0])
    if levels < 3:
        raise ValueError("Page's test needs at least three levels")
    ranked = [average_ranks(list(row)) for row in blocks]
    statistic = sum(
        (position * rank for row in ranked for position, rank in enumerate(row, start=1)),
        Fraction(0),
    )
    seeds = len(blocks)
    tied = any(len(set(row)) != levels for row in blocks)
    if not tied and levels <= 8:
        block = _page_block_counts(levels)
        totals = {0: 1}
        for _ in range(seeds):
            combined: dict[int, int] = {}
            for left, ways in totals.items():
                for right, more in block.items():
                    combined[left + right] = combined.get(left + right, 0) + ways * more
            totals = combined
        observed = int(statistic)
        p_value = float(
            Fraction(sum(ways for score, ways in totals.items() if score >= observed))
            / math.factorial(levels) ** seeds
        )
        method = "exact"
    else:
        centre = Fraction(seeds * levels * (levels + 1) ** 2, 4)
        variance = Fraction(seeds * levels**2 * (levels + 1) * (levels**2 - 1), 144)
        p_value = 1 - _NORMAL.cdf(float(statistic - centre) / math.sqrt(float(variance)))
        method = "asymptotic"
    block_centre = Fraction(levels * (levels + 1) ** 2, 4)
    against = Fraction(
        sum(1 for row in ranked if sum(p * r for p, r in enumerate(row, start=1)) < block_centre),
        seeds,
    )
    decreases = tuple(
        Fraction(sum(1 for row in blocks if row[j + 1] < row[j]), seeds) for j in range(levels - 1)
    )
    return PageTest(statistic, p_value, method, against, decreases)


# --- One comparison and a family -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Everything reported for one paired comparison of ``n`` seeds.

    ``identical`` (every ``d_s`` is 0) leaves every test and interval ``None``. ``holm_p``
    is the Holm-adjusted permutation p-value within the family; the ``adjusted`` intervals
    are at the Bonferroni level ``alpha / m`` with ``RESAMPLES_ADJUSTED`` resamples.
    """

    comparison_id: str
    n: int
    identical: bool
    estimate: Fraction
    positive: int
    negative: int
    zeros: int
    permutation: PermutationTest | None
    holm_p: Fraction | None
    intervals: tuple[Interval, ...]
    adjusted: tuple[Interval, ...]
    wilcoxon: Wilcoxon | None


def compare_paired(
    diffs: Sequence[Fraction],
    *,
    comparison_id: str,
    analysis_seed: int = 0,
    alpha: Fraction = Fraction(1, 20),
    family_size: int = 1,
    flips: int = FLIPS,
    resamples: int = RESAMPLES_95,
    adjusted_resamples: int = RESAMPLES_ADJUSTED,
) -> PairedComparison:
    """Permutation test, 95 percent and adjusted intervals, and the rank sensitivity."""
    _check(diffs)
    if type(family_size) is not int or family_size < 1:
        raise ValueError("The family size must be a positive integer")
    counts = (
        sum(1 for d in diffs if d > 0),
        sum(1 for d in diffs if d < 0),
        sum(1 for d in diffs if d == 0),
    )
    estimate = mean(diffs)
    if counts[2] == len(diffs):
        return PairedComparison(
            comparison_id, len(diffs), True, estimate, *counts, None, None, (), (), None
        )
    keyed = {"comparison_id": comparison_id, "analysis_seed": analysis_seed}
    level = alpha / family_size
    intervals = (
        t_interval(diffs, alpha=alpha),
        bca_interval(diffs, alpha=alpha, resamples=resamples, **keyed),
        bootstrap_t_interval(diffs, alpha=alpha, resamples=resamples, **keyed),
    )
    adjusted = (
        ()
        if family_size == 1
        else (
            t_interval(diffs, alpha=level),
            bca_interval(diffs, alpha=level, resamples=adjusted_resamples, **keyed),
            bootstrap_t_interval(diffs, alpha=level, resamples=adjusted_resamples, **keyed),
        )
    )
    permutation = sign_flip_test(diffs, flips=flips, **keyed)
    return PairedComparison(
        comparison_id,
        len(diffs),
        False,
        estimate,
        *counts,
        permutation,
        permutation.p_value,
        intervals,
        adjusted,
        wilcoxon_pratt(diffs),
    )


def compare_family(
    family: Mapping[str, Sequence[Fraction]],
    *,
    analysis_seed: int = 0,
    alpha: Fraction = Fraction(1, 20),
    flips: int = FLIPS,
    resamples: int = RESAMPLES_95,
    adjusted_resamples: int = RESAMPLES_ADJUSTED,
) -> dict[str, PairedComparison]:
    """Compare every member of a pre-registered family; Holm adjusts the tested members.

    Identical members (ties rule) are not tested and do not count towards ``m``.
    """
    tested = [name for name, diffs in family.items() if any(d != 0 for d in diffs)]
    size = max(1, len(tested))
    results = {
        name: compare_paired(
            diffs,
            comparison_id=name,
            analysis_seed=analysis_seed,
            alpha=alpha,
            family_size=size,
            flips=flips,
            resamples=resamples,
            adjusted_resamples=adjusted_resamples,
        )
        for name, diffs in family.items()
    }
    adjusted = holm(
        {
            name: result.permutation.p_value
            for name, result in results.items()
            if result.permutation is not None
        }
    )
    return {name: replace(result, holm_p=adjusted.get(name)) for name, result in results.items()}
