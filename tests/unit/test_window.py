"""Waiting mass and the window rule on Toy 1, against hand-derived step functions."""

from fractions import Fraction

from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.window import (
    WindowOption,
    attributed_from_waiting,
    choose_window,
    evaluate_windows,
    resynchronized,
)
from tests.fixtures.toys import MINUTE_MS as M
from tests.fixtures.toys import toy1
from tests.unit.test_forked_attribution import POLICIES

HOUR = 60 * M


def _long_run():  # noqa: ANN202 - test helper
    inputs = toy1()
    # A window longer than the horizon: the long branch runs to H = 1,000 min.
    return inputs, run_attribution(inputs, POLICIES["throughput-greedy"](), window_ms=10**9)


def test_toy1_waiting_step_functions_match_the_timeline() -> None:
    _, result = _long_run()
    rows = [r for r in result.waiting if r.tenant == "B"]
    steps = {
        branch: [(r.time_ms // M, r.waiting_gpus) for r in rows if r.branch == branch]
        for branch in ("curtailed", "counterfactual")
    }
    # Curtailed: J4 queued; J3 checkpointing at 49, paused at 50 with J4 deferred, restoring
    # 110-112 with J4 queued; J4 alone until J3 ends at 243.
    assert steps["curtailed"] == [(40, 8), (49, 16), (112, 8), (243, 0)]
    # Counterfactual: J4 queued behind J3 until 180.
    assert steps["counterfactual"] == [(40, 8), (180, 0)]
    assert all(r.rollback_gpu_ms == 0 for r in result.waiting)


def test_the_waiting_mass_identity_gives_toy1_attribution() -> None:
    _, result = _long_run()
    curtailed = [r for r in result.waiting if r.branch == "curtailed"]
    counterfactual = [r for r in result.waiting if r.branch == "counterfactual"]
    # B: J3 and J4 are each 63 min late, 8 GPUs each: 1,008 GPU-min.
    assert attributed_from_waiting(curtailed, counterfactual, "B", 1_000 * M) == 1_008 * M
    # By 170 min only 504 GPU-min have accrued: the [110, 112) restore and J4's queue.
    assert attributed_from_waiting(curtailed, counterfactual, "B", 170 * M) == 504 * M
    assert attributed_from_waiting(curtailed, counterfactual, "A", 1_000 * M) == 0
    # The queues agree from 243 min on: re-synchronized for an hour from 303 min.
    assert not resynchronized(curtailed, counterfactual, "B", 302 * M)
    assert resynchronized(curtailed, counterfactual, "B", 303 * M)
    total = sum(8 * r.attributed_ms for r in result.attributions)
    assert total == 1_008 * M


def test_the_window_rule_keeps_twelve_hours_on_toy1() -> None:
    inputs, result = _long_run()
    event = inputs.events[0]
    (window,) = result.windows
    options = evaluate_windows(
        {event.event_id: (window.window.cut_ms, event.end_ms, window.window.end_ms)},
        result.waiting,
        ("A", "B"),
    )
    table = [
        (
            o.window_ms,
            o.total_abs_gpu_ms // M,
            o.resynchronized_abs_gpu_ms // M,
            o.resynchronized_pairs,
        )
        for o in options
    ]
    # Ends: 1 h -> 170, 3 h -> 290, 6 h -> 470, 12 h -> 830 min, next notice -> H = 1,000.
    assert table == [
        (HOUR, 504, 0, 1),
        (3 * HOUR, 1_008, 0, 1),
        (6 * HOUR, 1_008, 1_008, 2),
        (12 * HOUR, 1_008, 1_008, 2),
        (None, 1_008, 1_008, 2),
    ]
    assert [o.share for o in options] == [0, 0, 1, 1, 1]
    assert choose_window(options).window_ms == 12 * HOUR


def test_the_rule_falls_back_to_the_next_notice_when_twelve_hours_fail() -> None:
    def option(window_ms: int | None, share: Fraction) -> WindowOption:
        return WindowOption(window_ms, 100, int(100 * share), share, 1, 1)

    failing = [
        option(HOUR, Fraction(1)),
        option(12 * HOUR, Fraction(1, 2)),
        option(None, Fraction(96, 100)),
    ]
    assert choose_window(failing).window_ms is None
    assert choose_window([option(12 * HOUR, Fraction(95, 100))]).window_ms == 12 * HOUR
