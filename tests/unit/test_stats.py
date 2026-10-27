import math
from fractions import Fraction

import pytest

from fairdr.metrics.stats import (
    mean,
    monte_carlo_se,
    paired_bootstrap,
    sample_sd,
    sign_test,
    student_t_interval,
    theil,
)
from fairdr.rng import DrawKey, generator

SEEDS = [Fraction(seed, 7) for seed in range(30)]


def test_bootstrap_bounds_are_the_250th_and_9750th_resample_means() -> None:
    rows = generator(DrawKey(0, "boot.resample", "feasibility.S", 0)).integers(
        0, 30, size=(10_000, 30)
    )
    values = [float(value) for value in SEEDS]
    ordered = sorted(math.fsum(values[i] for i in row) / 30 for row in rows.tolist())
    interval = paired_bootstrap(SEEDS, comparison_id="feasibility.S")
    assert interval.estimate == Fraction(29, 14)
    assert (interval.lower, interval.upper, interval.n) == (ordered[249], ordered[9_749], 30)
    assert interval.lower < float(interval.estimate) < interval.upper


def test_bootstrap_is_keyed_by_comparison_and_analysis_seed() -> None:
    first = paired_bootstrap(SEEDS, comparison_id="feasibility.S")
    assert paired_bootstrap(SEEDS, comparison_id="feasibility.S") == first
    assert paired_bootstrap(SEEDS, comparison_id="feasibility.M1") != first
    assert paired_bootstrap(SEEDS, comparison_id="feasibility.S", analysis_seed=1) != first


def test_bonferroni_level_uses_the_84th_and_9917th_values() -> None:
    rows = generator(DrawKey(0, "boot.resample", "primary.M1", 0)).integers(
        0, 30, size=(10_000, 30)
    )
    values = [float(value) for value in SEEDS]
    ordered = sorted(math.fsum(values[i] for i in row) / 30 for row in rows.tolist())
    interval = paired_bootstrap(SEEDS, comparison_id="primary.M1", alpha=Fraction(1, 60))
    assert (interval.lower, interval.upper) == (ordered[83], ordered[9_916])


def test_bootstrap_of_a_constant_is_that_constant() -> None:
    interval = paired_bootstrap([Fraction(3, 2)] * 5, comparison_id="c")
    assert (interval.estimate, interval.lower, interval.upper) == (Fraction(3, 2), 1.5, 1.5)
    with pytest.raises(ValueError):
        paired_bootstrap([], comparison_id="c")


def test_t_interval_standard_error_and_sign_test() -> None:
    values = [Fraction(1), Fraction(2), Fraction(3)]
    assert (mean(values), sample_sd(values)) == (2, 1.0)
    interval = student_t_interval(values)
    half = 4.303 / math.sqrt(3)
    assert (interval.lower, interval.upper) == (2 - half, 2 + half)
    assert monte_carlo_se(values) == 1 / math.sqrt(3)
    thirty = student_t_interval(SEEDS)
    assert thirty.upper - float(thirty.estimate) == pytest.approx(
        2.045 * sample_sd(SEEDS) / math.sqrt(30), rel=1e-15
    )
    test = sign_test([Fraction(v) for v in (1, 1, 1, -1, 0)])
    assert (test.positive, test.negative, test.ties, test.p_value) == (3, 1, 1, Fraction(5, 8))
    assert sign_test([Fraction(0)]).p_value == 1


def test_theil_runs_from_zero_to_log_n() -> None:
    assert theil([Fraction(2)] * 5) == 0
    assert theil([Fraction(1), *[Fraction(0)] * 4]) == pytest.approx(math.log(5), rel=1e-15)
    assert theil([Fraction(0)] * 3) == 0
    with pytest.raises(ValueError):
        theil([Fraction(-1), Fraction(1)])
