"""Dependable relief, feasible depth and the start-hour bootstrap."""

import math

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from fairdr.flexibility.windows import (
    block_indices,
    empirical_cap,
    exceedance,
    feasible_depth,
    lower_quantile,
    relief_floor,
    relief_share,
    required_pause_share,
    select_starts,
    window_max,
    window_min,
)
from fairdr.rng import DrawKey, generator

NAN = math.nan


def test_window_extremes_match_brute_force_and_propagate_gaps() -> None:
    values = np.array([3.0, 1.0, 4.0, 1.0, 5.0, NAN, 2.0])
    np.testing.assert_array_equal(window_min(values, 2), [1, 1, 1, 1, NAN, NAN])
    np.testing.assert_array_equal(window_max(values, 3), [4, 4, 5, NAN, NAN])
    np.testing.assert_array_equal(relief_floor(values, 1), values)
    with pytest.raises(ValueError, match="positive whole number"):
        window_min(values, 0)
    with pytest.raises(ValueError, match="shorter"):
        window_min(values, 8)


def test_feasible_depth_holds_a_cap_fixed_at_the_start() -> None:
    power = np.array([100.0, 100.0, 120.0, 100.0])
    relief = np.full(4, 20.0)
    # Start 0: remaining load peaks at 80 -> 20 percent; start 1: the 120 W hour leaves 100 W
    # against a 100 W start -> 0; start 2: 1 - 100/120.
    np.testing.assert_allclose(feasible_depth(power, relief, 2), [0.2, 0.0, 1 - 100 / 120])
    np.testing.assert_allclose(relief_share(power, relief, 2), [0.2, 0.2, 20 / 120])


def test_feasible_depth_is_missing_for_incomplete_or_empty_windows() -> None:
    power = np.array([0.0, 100.0, NAN, 100.0])
    relief = np.array([0.0, 10.0, 10.0, 10.0])
    assert np.isnan(feasible_depth(power, relief, 1)[[0, 2]]).all()
    assert feasible_depth(power, relief, 1)[1] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="align"):
        feasible_depth(power, relief[:3], 1)


def test_window_mean_reference_sets_the_cap_from_the_mean_load() -> None:
    power = np.array([100.0, 100.0, 120.0, 100.0])
    relief = np.full(4, 20.0)
    # Start 0: remaining load peaks at 80 W against a 100 W mean; starts 1 and 2: 100 W
    # against a 110 W mean.
    np.testing.assert_allclose(
        feasible_depth(power, relief, 2, "mean"), [0.2, 1 - 100 / 110, 1 - 100 / 110]
    )
    np.testing.assert_allclose(
        feasible_depth(power, relief, 1, "mean"), feasible_depth(power, relief, 1)
    )


def test_window_mean_reference_is_missing_for_incomplete_or_empty_windows() -> None:
    power = np.array([0.0, 0.0, 100.0, NAN, 100.0])
    relief = np.array([0.0, 0.0, 10.0, 10.0, 10.0])
    depth = feasible_depth(power, relief, 2, "mean")
    assert np.isnan(depth[[0, 2, 3]]).all()
    assert depth[1] == pytest.approx(1 - 90 / 50)
    with pytest.raises(ValueError, match="reference"):
        feasible_depth(power, relief, 1, "end")


@given(
    st.lists(st.floats(10.0, 1000.0), min_size=6, max_size=6),
    st.lists(st.floats(0.0, 0.99), min_size=6, max_size=6),
    st.integers(1, 6),
)
def test_window_mean_depth_exceeds_start_depth_when_load_grows(power, fractions, hours) -> None:
    p = np.array(power)
    r = p * np.array(fractions)
    start = feasible_depth(p, r, hours)
    mean = feasible_depth(p, r, hours, "mean")
    window_mean = np.lib.stride_tricks.sliding_window_view(p, hours).mean(axis=-1)
    gap = window_mean - p[: p.size - hours + 1]
    decided = np.abs(gap) > 1e-9 * window_mean
    np.testing.assert_array_equal((mean > start)[decided], (gap > 0)[decided])
    np.testing.assert_allclose(mean[~decided], start[~decided], rtol=1e-6, atol=1e-6)


@given(
    st.lists(st.floats(1.0, 1e4), min_size=6, max_size=6),
    st.lists(st.floats(0.0, 1.0), min_size=6, max_size=6),
    st.integers(1, 6),
)
def test_constant_power_makes_depth_equal_relief_share(level, fractions, hours) -> None:
    power = np.full(6, level[0])
    relief = power * np.array(fractions)
    share = relief_share(power, relief, hours)
    np.testing.assert_allclose(feasible_depth(power, relief, hours), share, atol=1e-12)
    np.testing.assert_allclose(feasible_depth(power, relief, hours, "mean"), share, atol=1e-12)


@given(
    st.lists(st.floats(10.0, 1000.0), min_size=5, max_size=5),
    st.lists(st.floats(0.01, 1.0), min_size=5, max_size=5),
    st.floats(0.0, 0.95),
    st.integers(1, 5),
)
def test_depth_is_feasible_exactly_when_pausing_suffices(power, fractions, depth, hours) -> None:
    p = np.array(power)
    r = p * np.array(fractions)
    d_star = feasible_depth(p, r, hours)
    need = required_pause_share(p, r, hours, depth)
    assume(np.all(np.abs(d_star - depth) > 1e-9))
    np.testing.assert_array_equal(d_star >= depth, need <= 1.0)


def test_required_pause_share_examples() -> None:
    power = np.array([100.0, 110.0, 100.0])
    relief = np.array([50.0, 40.0, 50.0])
    # Cap 75 W from start 0: needs 25/50, then 35/40 in the second hour; from start 1 the cap
    # is 82.5 W, needing 27.5/40 and then 17.5/50.
    np.testing.assert_allclose(required_pause_share(power, relief, 2, 0.25), [35 / 40, 27.5 / 40])
    assert required_pause_share(power, relief, 1, 0.0).tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="depth"):
        required_pause_share(power, relief, 1, 1.0)


def test_quantiles_drop_missing_values() -> None:
    values = np.array([1.0, 2.0, NAN, 3.0, 4.0])
    assert lower_quantile(values, 0.5) == pytest.approx(2.5)
    assert lower_quantile(values, 0.95) == pytest.approx(np.quantile([1, 2, 3, 4], 0.05))
    assert math.isnan(lower_quantile(np.array([NAN]), 0.5))
    with pytest.raises(ValueError, match="alpha"):
        lower_quantile(values, 1.0)


def test_empirical_cap_is_covered_at_least_alpha_of_the_time() -> None:
    values = np.arange(1.0, 21.0)
    for alpha in (0.5, 0.8, 0.9, 0.95, 0.99):
        cap = empirical_cap(values, alpha)
        assert np.mean(values >= cap) >= alpha
        assert cap == sorted(values)[20 - math.ceil(alpha * 20)]
    assert math.isnan(empirical_cap(np.array([NAN]), 0.5))


def test_exceedance_counts_finite_values() -> None:
    assert exceedance(np.array([0.1, 0.2, NAN, 0.3]), [0.15, 0.3, 0.5]) == [2 / 3, 1 / 3, 0.0]
    assert all(math.isnan(x) for x in exceedance(np.array([NAN]), [0.1]))


def test_block_indices_are_keyed_consecutive_blocks() -> None:
    key = DrawKey(0, "flexibility.blocks", "replicate.0")
    first = block_indices(100, 24, generator(key))
    np.testing.assert_array_equal(first, block_indices(100, 24, generator(key)))
    assert first.shape == (100,) and first.min() >= 0 and first.max() < 100
    for start in range(0, 96, 24):
        np.testing.assert_array_equal(np.diff(first[start : start + 24]), np.ones(23))
    with pytest.raises(ValueError, match="block"):
        block_indices(10, 11, generator(key))


def test_select_starts_keeps_existing_positions_and_hours_of_day() -> None:
    values = np.arange(48.0)
    np.testing.assert_array_equal(select_starts(values, None, (14, 15)), [14, 15, 38, 39])
    index = np.array([46, 47, 50, 14], dtype=np.intp)
    np.testing.assert_array_equal(select_starts(values, index), [46, 47, 14])
    np.testing.assert_array_equal(select_starts(values, index, (14,)), [14])
    with pytest.raises(ValueError, match="Hours of day"):
        select_starts(values, None, (24,))
