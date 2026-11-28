"""Seed-level statistics: the paired bootstrap of metrics section 7 and its companions.

The seed is the unit of analysis; callers pass one value per seed and never pool jobs
across seeds. Resampling uses the keyed ``boot.resample`` stream, so an interval is a pure
function of its values, comparison ID and analysis seed. Point estimates are exact; the
resampled statistics are binary floats summed with ``math.fsum``.
"""

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.rng import DrawKey, generator

RESAMPLES = 10_000
STREAM = "boot.resample"
T_975 = {
    1: Fraction("12.706"),
    2: Fraction("4.303"),
    3: Fraction("3.182"),
    4: Fraction("2.776"),
    5: Fraction("2.571"),
    6: Fraction("2.447"),
    7: Fraction("2.365"),
    8: Fraction("2.306"),
    9: Fraction("2.262"),
    10: Fraction("2.228"),
    11: Fraction("2.201"),
    12: Fraction("2.179"),
    13: Fraction("2.160"),
    14: Fraction("2.145"),
    15: Fraction("2.131"),
    16: Fraction("2.120"),
    17: Fraction("2.110"),
    18: Fraction("2.101"),
    19: Fraction("2.093"),
    20: Fraction("2.086"),
    21: Fraction("2.080"),
    22: Fraction("2.074"),
    23: Fraction("2.069"),
    24: Fraction("2.064"),
    25: Fraction("2.060"),
    26: Fraction("2.056"),
    27: Fraction("2.052"),
    28: Fraction("2.048"),
    29: Fraction("2.045"),
}
"""Two-sided 95 percent Student t quantiles by degrees of freedom, to three decimals."""


@dataclass(frozen=True, slots=True)
class Interval:
    """A point estimate with an interval from ``n`` seed values."""

    estimate: Fraction
    lower: float
    upper: float
    n: int


def scaled(values: Sequence[Fraction]) -> tuple[tuple[int, ...], int] | None:
    """Integers ``a`` and one positive denominator ``c`` with ``values[i] == a[i] / c``, or
    ``None`` when a value is not an exact rational (``int`` or ``Fraction``).

    Sums, squares and comparisons of the integers give the same exact results as the
    fractions without a gcd per operation, which dominates exact arithmetic on values with
    long denominators (ratios over many jobs). The last few results are kept, since one
    comparison reads the same values several times.
    """
    if not all(isinstance(value, int | Fraction) for value in values):
        return None
    return _scaled(tuple(values))


@functools.lru_cache(maxsize=8)
def _scaled(values: tuple[Fraction | int, ...]) -> tuple[tuple[int, ...], int]:
    common = math.lcm(*(value.denominator for value in values))
    return tuple(value.numerator * (common // value.denominator) for value in values), common


def mean(values: Sequence[Fraction]) -> Fraction:
    if not values:
        raise ValueError("A mean needs at least one value")
    exact = scaled(values)
    if exact is None:
        return sum(values, Fraction(0)) / len(values)
    numerators, common = exact
    return Fraction(sum(numerators), common * len(values))


def squared_deviations(values: Sequence[Fraction]) -> tuple[int, int] | None:
    """``(p, q)`` with ``sum((value - mean)^2) == p / q`` exactly, or ``None`` when a value
    is not an exact rational.

    With ``values[i] == a[i] / c``: ``p = n * sum(a^2) - sum(a)^2`` and ``q = n * c^2``.
    Integer true division is correctly rounded, so ``p / q`` is the float of the exact sum.
    """
    exact = scaled(values)
    if exact is None:
        return None
    numerators, common = exact
    total = sum(numerators)
    count = len(values)
    return count * sum(value * value for value in numerators) - total * total, count * common**2


def sample_sd(values: Sequence[Fraction]) -> float:
    """Sample standard deviation with ``n - 1`` in the denominator."""
    if len(values) < 2:
        raise ValueError("A standard deviation needs at least two values")
    exact = squared_deviations(values)
    if exact is None:
        centre = mean(values)
        return math.sqrt(sum((value - centre) ** 2 for value in values) / (len(values) - 1))
    spread, denominator = exact
    return math.sqrt(spread / (denominator * (len(values) - 1)))


def _rank(count: int, fraction: Fraction) -> int:
    """One-based nearest rank of the ``fraction`` quantile among ``count`` sorted values."""
    return max(1, math.ceil(fraction * count))


def paired_bootstrap(
    diffs: Sequence[Fraction],
    *,
    comparison_id: str,
    analysis_seed: int = 0,
    alpha: Fraction = Fraction(1, 20),
) -> Interval:
    """Percentile interval of the mean of per-seed values ``d_s`` (metrics section 7).

    One generator from stream ``boot.resample``, entity ``comparison_id``, root
    ``analysis_seed`` draws ``integers(0, S, size=(10000, S))``. Each resample's statistic
    is ``fsum(d) / S``; the bounds are the nearest-rank ``alpha / 2`` and ``1 - alpha / 2``
    order statistics, the 250th and 9,750th of 10,000 at the default level.
    """
    if not diffs:
        raise ValueError("The bootstrap needs at least one seed")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    count = len(diffs)
    values = [float(value) for value in diffs]
    rows = generator(DrawKey(analysis_seed, STREAM, comparison_id, 0)).integers(
        0, count, size=(RESAMPLES, count)
    )
    statistics = sorted(math.fsum(values[index] for index in row) / count for row in rows.tolist())
    return Interval(
        mean(diffs),
        statistics[_rank(RESAMPLES, alpha / 2) - 1],
        statistics[_rank(RESAMPLES, 1 - alpha / 2) - 1],
        count,
    )


def student_t_interval(values: Sequence[Fraction]) -> Interval:
    """``mean +/- t(0.975, n - 1) * sd / sqrt(n)``."""
    count = len(values)
    if count - 1 not in T_975:
        raise ValueError("The t interval is tabulated for 2 to 30 values")
    centre = mean(values)
    half = float(T_975[count - 1]) * sample_sd(values) / math.sqrt(count)
    return Interval(centre, float(centre) - half, float(centre) + half, count)


def monte_carlo_se(values: Sequence[Fraction]) -> float:
    """``sd / sqrt(n)``, the Monte Carlo standard error of the seed mean."""
    return sample_sd(values) / math.sqrt(len(values))


@dataclass(frozen=True, slots=True)
class SignTest:
    """Exact two-sided sign test on the nonzero signs; ties are dropped."""

    positive: int
    negative: int
    ties: int
    p_value: Fraction


def sign_test(diffs: Sequence[Fraction]) -> SignTest:
    positive = sum(1 for value in diffs if value > 0)
    negative = sum(1 for value in diffs if value < 0)
    count = positive + negative
    tail = sum(math.comb(count, k) for k in range(min(positive, negative) + 1))
    return SignTest(
        positive,
        negative,
        len(diffs) - count,
        min(Fraction(1), Fraction(2 * tail, 2**count)),
    )


def theil(values: Sequence[Fraction]) -> float:
    """Theil T index ``(1/n) sum (y/mu) ln(y/mu)`` with ``0 ln 0 = 0``; 0 if ``mu = 0``.

    It runs from 0 to ``ln n`` and needs nonnegative values.
    """
    if any(value < 0 for value in values):
        raise ValueError("The Theil index needs nonnegative values")
    centre = mean(values)
    if centre == 0:
        return 0.0
    terms = [float(value / centre) * math.log(value / centre) for value in values if value != 0]
    return math.fsum(terms) / len(values)
