"""Paired inference: agreement with SciPy on fixed inputs, coverage by simulation, keys.

SciPy is a development dependency used only here; the implementation does not import it.
"""

import hashlib
import math
from fractions import Fraction
from typing import Any

import numpy as np
import pytest
from scipy import stats

from fairdr.metrics.inference import (
    FLIP_STREAM,
    RESAMPLES_95,
    average_ranks,
    bca_interval,
    bootstrap_t_interval,
    compare_family,
    compare_paired,
    hodges_lehmann,
    holm,
    page_trend_test,
    sign_flip_test,
    student_t_quantile,
    t_interval,
    wilcoxon_pratt,
)
from fairdr.metrics.stats import paired_bootstrap
from fairdr.rng import DrawKey, generator

SKEWED = [Fraction(v) for v in (3, -1, 4, 1, -5, 9, 2, 6, -5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4)]


def _sample(entity: str, count: int, shift: float, *, skewed: bool) -> list[Fraction]:
    draw = generator(DrawKey(0, "test.coverage", entity, 0))
    values = draw.exponential(1.0, size=count) - 1.0 if skewed else draw.normal(0.0, 1.0, count)
    return [Fraction(float(value) + shift) for value in values]


# --- Against SciPy on fixed inputs -----------------------------------------------------------


@pytest.mark.parametrize("df", [1, 2, 5, 29, 120])
@pytest.mark.parametrize("p", [0.5 + 1e-9, 0.9, 0.975, 0.99583, 0.999])
def test_t_quantiles_match_scipy(p: float, df: int) -> None:
    assert student_t_quantile(p, df) == pytest.approx(stats.t.ppf(p, df), rel=1e-10)
    assert student_t_quantile(1 - p, df) == pytest.approx(stats.t.ppf(1 - p, df), rel=1e-10)


@pytest.mark.parametrize("alpha", [Fraction(1, 20), Fraction(1, 60)])
def test_t_interval_matches_scipy(alpha: Fraction) -> None:
    interval = t_interval(SKEWED, alpha=alpha)
    data = np.array([float(v) for v in SKEWED])
    low, high = stats.t.interval(
        1 - float(alpha), len(data) - 1, loc=data.mean(), scale=stats.sem(data)
    )
    assert (interval.lower, interval.upper) == (pytest.approx(low), pytest.approx(high))


def _scipy_exact_flip_p(values: list[Fraction]) -> float:
    """SciPy's exact sign-flip p-value: ``2^n`` resamples enumerate every sign pattern."""
    data = np.array([float(v) for v in values])

    def t(x: np.ndarray, axis: int) -> Any:
        return x.mean(axis=axis) / (x.std(axis=axis, ddof=1) / math.sqrt(x.shape[axis]))

    result: Any = stats.permutation_test(
        (data,), t, permutation_type="samples", n_resamples=2 ** len(values), vectorized=True
    )
    return float(result.pvalue)


def test_exact_sign_flip_test_matches_scipy() -> None:
    values = SKEWED[:12]
    result = sign_flip_test(values, comparison_id="c")
    assert result.exact and result.flips == 2**12
    assert float(result.p_value) == pytest.approx(_scipy_exact_flip_p(values), abs=1e-12)
    data = np.array([float(v) for v in values])
    student: Any = stats.ttest_1samp(data, 0)
    assert result.statistic == pytest.approx(float(student.statistic))


def test_random_sign_flips_agree_with_the_exact_p_value() -> None:
    values = [v - Fraction(5, 2) for v in SKEWED]
    exact = _scipy_exact_flip_p(values)
    result = sign_flip_test(values, comparison_id="c", flips=100_000)
    assert not result.exact and result.flips == 100_000
    assert abs(float(result.p_value) - exact) < 4 * math.sqrt(exact * (1 - exact) / 100_000)


def test_bca_matches_scipy_within_monte_carlo_error() -> None:
    data = np.array([float(v) for v in SKEWED])
    for alpha in (Fraction(1, 20), Fraction(1, 60)):
        ours = bca_interval(SKEWED, comparison_id="c", alpha=alpha, resamples=100_000)
        theirs = stats.bootstrap(
            (data,),
            np.mean,
            confidence_level=1 - float(alpha),
            method="BCa",
            n_resamples=100_000,
            rng=np.random.default_rng(1),
        ).confidence_interval
        width = theirs.high - theirs.low
        assert ours.lower is not None and ours.upper is not None
        assert abs(ours.lower - theirs.low) < 0.02 * width
        assert abs(ours.upper - theirs.high) < 0.02 * width


def test_bootstrap_t_uses_the_studentized_resamples() -> None:
    values = SKEWED
    rows = generator(DrawKey(0, "boot.resample", "c", 0)).integers(0, 20, size=(RESAMPLES_95, 20))
    data = np.array([float(v) for v in values])
    sample = data[rows]
    t = np.sort((sample.mean(axis=1) - data.mean()) / (sample.std(axis=1, ddof=1) / math.sqrt(20)))
    se = data.std(ddof=1) / math.sqrt(20)
    interval = bootstrap_t_interval(values, comparison_id="c")
    assert interval.lower == pytest.approx(data.mean() - t[9_749] * se, rel=1e-12)
    assert interval.upper == pytest.approx(data.mean() - t[249] * se, rel=1e-12)


@pytest.mark.parametrize(
    ("values", "method"),
    [
        ([1, -2, 3, 4, 5, -6, 7, 8, 9, 10, 11, -12], "exact"),
        ([0, 1, -1, 2, 2, -3, 4, 0, 5, 6], "permutation"),
        ([0, 0, 1, -1, 2, 2, -3, 4, 5, 6, 6, 7, -8, 9, 9, 10, 11, -12, 13, 14], "asymptotic"),
        (list(range(-20, 0)) + list(range(1, 41)), "asymptotic"),
    ],
)
def test_wilcoxon_pratt_matches_scipy(values: list[int], method: str) -> None:
    diffs = [Fraction(v) for v in values]
    ours = wilcoxon_pratt(diffs)
    theirs: Any = stats.wilcoxon(values, zero_method="pratt")
    assert ours.method == method
    assert float(min(ours.r_plus, ours.r_minus)) == pytest.approx(theirs.statistic)
    assert ours.p_value == pytest.approx(theirs.pvalue, rel=1e-9)


def test_hodges_lehmann_is_the_median_walsh_average() -> None:
    # Walsh averages of 1, 2, 9: 1, 1.5, 2, 5, 5.5, 9; the median is (2 + 5) / 2.
    assert hodges_lehmann([Fraction(1), Fraction(2), Fraction(9)]) == Fraction(7, 2)
    data = [Fraction(v) for v in (1, 2, 9, 4)]
    walsh = sorted((data[i] + data[j]) / 2 for i in range(4) for j in range(i, 4))
    assert hodges_lehmann(data) == (walsh[4] + walsh[5]) / 2


@pytest.mark.parametrize(
    "table",
    [
        [[1, 4, 2, 3], [2, 3, 4, 1], [1, 2, 3, 4], [4, 1, 3, 2], [2, 1, 4, 3], [1, 3, 2, 4]],
        [[v + (s % 3) * w for w, v in enumerate((5, 1, 4, 2, 3))] for s in range(30)],
        [[1, 1, 2], [2, 3, 3], [1, 2, 2], [3, 1, 2]],
    ],
)
def test_page_trend_test_matches_scipy(table: list[list[int]]) -> None:
    ours = page_trend_test([[Fraction(v) for v in row] for row in table])
    method = "exact" if ours.method == "exact" else "asymptotic"
    theirs: Any = stats.page_trend_test(table, method=method)
    assert float(ours.statistic) == pytest.approx(theirs.statistic)
    assert ours.p_value == pytest.approx(theirs.pvalue, rel=1e-9)


def test_average_ranks_share_tied_positions() -> None:
    assert average_ranks([Fraction(v) for v in (5, 1, 5, 3)]) == [
        Fraction(7, 2),
        Fraction(1),
        Fraction(7, 2),
        Fraction(2),
    ]


def test_page_reports_seeds_against_the_expected_order() -> None:
    blocks = [[Fraction(v) for v in row] for row in ([1, 2, 3], [3, 2, 1], [1, 3, 2], [2, 1, 3])]
    result = page_trend_test(blocks)
    # Rank scores 14, 10, 13, 13 against a null mean of 12: one seed below it.
    assert result.against == Fraction(1, 4)
    assert result.decreases == (Fraction(2, 4), Fraction(2, 4))


def test_holm_steps_down_and_keeps_monotone() -> None:
    adjusted = holm({"a": Fraction(1, 100), "b": Fraction(4, 100), "c": Fraction(3, 100)})
    assert adjusted == {"a": Fraction(3, 100), "c": Fraction(6, 100), "b": Fraction(6, 100)}
    assert holm({"a": Fraction(1, 2), "b": Fraction(9, 10)}) == {"a": 1, "b": 1}


# --- Coverage and size by simulation --------------------------------------------------------


def test_sign_flip_test_holds_its_size_and_has_power() -> None:
    reps = 400
    null = sum(
        sign_flip_test(
            _sample(f"n{r}", 30, 0.0, skewed=False), comparison_id=f"n{r}", flips=1_999
        ).p_value
        <= Fraction(1, 20)
        for r in range(reps)
    )
    shifted = sum(
        sign_flip_test(
            _sample(f"s{r}", 30, 0.8, skewed=False), comparison_id=f"s{r}", flips=1_999
        ).p_value
        <= Fraction(1, 20)
        for r in range(100)
    )
    # Size 0.05: 400 replications give a 99.9 percent band of about 0.017 to 0.083.
    assert 7 <= null <= 33
    assert shifted >= 95


@pytest.mark.parametrize("skewed", [False, True])
def test_bootstrap_intervals_cover_the_mean(skewed: bool) -> None:
    reps = 300
    covered = {"t": 0, "bca": 0, "bootstrap-t": 0}
    for r in range(reps):
        values = _sample(f"c{r}{skewed}", 30, 0.5, skewed=skewed)
        for interval in (
            t_interval(values),
            bca_interval(values, comparison_id=f"c{r}", resamples=2_000),
            bootstrap_t_interval(values, comparison_id=f"c{r}", resamples=2_000),
        ):
            assert interval.lower is not None and interval.upper is not None
            covered[interval.method] += interval.lower <= 0.5 <= interval.upper
    # Nominal 0.95: 300 replications give a 99.9 percent band of about 0.91 to 0.99.
    assert all(272 <= hits <= 298 for hits in covered.values()), covered


# --- Determinism, keys and the ties rule ----------------------------------------------------


def test_sign_flip_stream_is_pinned() -> None:
    bits = generator(DrawKey(0, FLIP_STREAM, "primary.M1", 0)).integers(0, 2, size=(4, 30))
    assert bits.dtype == np.int64
    assert bits[0].tolist() == [
        1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1,
    ]  # fmt: skip
    digest = hashlib.sha256(np.ascontiguousarray(bits, dtype="<i8").tobytes()).hexdigest()
    assert digest == "46cd6c9bdac6764b30f2f923a9fe5fa5d9c41601227edb662e672420f39e592c"


def test_results_are_keyed_by_comparison_and_analysis_seed() -> None:
    values = [v - Fraction(4) for v in SKEWED] + SKEWED
    first = sign_flip_test(values, comparison_id="a", flips=5_000)
    assert sign_flip_test(values, comparison_id="a", flips=5_000) == first
    assert sign_flip_test(values, comparison_id="b", flips=5_000) != first
    assert sign_flip_test(values, comparison_id="a", flips=5_000, analysis_seed=1) != first
    assert bca_interval(values, comparison_id="a") == bca_interval(values, comparison_id="a")


def test_bca_shares_the_percentile_bootstrap_resamples() -> None:
    # The first 10,000 rows of the larger draw are the percentile bootstrap's rows, so a
    # BCa interval with zero bias and acceleration would sit on the same order statistics.
    small = generator(DrawKey(0, "boot.resample", "c", 0)).integers(0, 20, size=(10_000, 20))
    large = generator(DrawKey(0, "boot.resample", "c", 0)).integers(0, 20, size=(50_000, 20))
    assert np.array_equal(large[:10_000], small)
    assert (
        paired_bootstrap(SKEWED, comparison_id="c").estimate
        == bca_interval(SKEWED, comparison_id="c").estimate
    )


def test_ties_rule_reports_identical_and_skips_every_test() -> None:
    zeros = [Fraction(0)] * 30
    result = compare_paired(zeros, comparison_id="tie")
    assert result.identical and result.permutation is None and result.wilcoxon is None
    assert (result.intervals, result.adjusted, result.holm_p) == ((), (), None)
    family = compare_family(
        {"tie": zeros, "real": SKEWED, "also": [v - 4 for v in SKEWED]},
        flips=2_000,
        resamples=1_000,
        adjusted_resamples=1_000,
    )
    assert family["tie"].identical and family["tie"].holm_p is None
    # Two tested members: Holm doubles the smaller p-value at most.
    real, also = family["real"], family["also"]
    assert real.permutation is not None and also.permutation is not None
    smaller = min(real.permutation.p_value, also.permutation.p_value)
    assert min(real.holm_p or 1, also.holm_p or 1) == min(1, 2 * smaller)
    assert [interval.alpha for interval in real.adjusted] == [Fraction(1, 40)] * 3
    assert real.adjusted[1].resamples == 1_000


def test_a_constant_nonzero_difference_is_tested_with_degenerate_intervals() -> None:
    result = compare_paired([Fraction(2)] * 12, comparison_id="k", flips=2_000)
    assert not result.identical
    assert result.permutation is not None and result.permutation.exact is False
    # Only the all-positive and all-negative patterns are as extreme: p = (1 + c) / 2,001.
    assert result.permutation.statistic == math.inf
    t, _, boot_t = result.intervals
    assert (t.lower, t.upper) == (2.0, 2.0) and (boot_t.lower, boot_t.upper) == (2.0, 2.0)


def test_bootstrap_t_leaves_a_bound_undefined_when_ties_dominate() -> None:
    # 28 of 30 values tied at 66, above the mean 989/15: about an eighth of the resamples
    # repeat 66, so t* is +infinity in the upper tail and the lower bound is undefined.
    values = [Fraction(66)] * 28 + [Fraction(60), Fraction(70)]
    interval = bootstrap_t_interval(values, comparison_id="ties")
    assert interval.lower is None
    assert interval.upper is not None and interval.upper > 989 / 15
    bca = bca_interval(values, comparison_id="ties")
    assert bca.lower is not None and bca.upper is not None
    assert bca.lower <= 66 <= bca.upper
