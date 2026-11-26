"""Waiting mass and the re-synchronization diagnostic on Toy 1 and hand-built steps."""

from fractions import Fraction

import pytest

from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.api import WaitingRecord
from fairdr.metrics.window import (
    RESYNC_TOLERANCE,
    attributed_from_waiting,
    evaluate_windows,
    resynchronized,
)
from tests.fixtures.toys import MINUTE_MS as M
from tests.fixtures.toys import toy1
from tests.unit.test_forked_attribution import POLICIES

HOUR = 60 * M


def _long_run():  # noqa: ANN202 - test helper
    inputs = toy1()
    # The default window runs to the next notice or the horizon: here H = 1,000 min.
    return inputs, run_attribution(inputs, POLICIES["throughput-greedy"]())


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


def test_the_window_table_on_toy1() -> None:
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
    # B's queues differ by 8 of at most 16 GPUs until 243 min: far beyond 1 percent, so the
    # tolerant version agrees with the exact one here.
    assert [(o.tolerant_abs_gpu_ms, o.tolerant_share, o.tolerant_pairs) for o in options] == [
        (o.resynchronized_abs_gpu_ms, o.share, o.resynchronized_pairs) for o in options
    ]


def _steps(branch: str, levels: list[tuple[int, int]], lost: int = 0) -> list[WaitingRecord]:
    rows = [WaitingRecord(1, branch, "A", t * M, level, 0) for t, level in levels]
    if lost:
        rows.append(WaitingRecord(1, branch, "A", 90 * M, levels[-1][1], lost))
    return rows


def test_the_tolerant_version_allows_one_percent_of_the_larger_branch() -> None:
    assert RESYNC_TOLERANCE == Fraction(1, 100)
    curtailed = _steps("curtailed", [(0, 1_000), (30, 1_000)])
    # 1,000 against 990 over the final hour [60, 120): within 1 percent of 1,000.
    within = _steps("counterfactual", [(0, 500), (30, 990)])
    assert resynchronized(curtailed, within, "A", 120 * M, tolerance=RESYNC_TOLERANCE)
    assert not resynchronized(curtailed, within, "A", 120 * M)
    # 989 is 11 GPUs away, more than 10.
    beyond = _steps("counterfactual", [(0, 500), (30, 989)])
    assert not resynchronized(curtailed, beyond, "A", 120 * M, tolerance=RESYNC_TOLERANCE)
    # The bound is 1 percent of the larger branch, either way round.
    assert resynchronized(within, curtailed, "A", 120 * M, tolerance=RESYNC_TOLERANCE)
    # An earlier difference does not count: 500 against 1,000 ends at 30 min.
    assert not resynchronized(curtailed, within, "A", 89 * M, tolerance=RESYNC_TOLERANCE)
    # A rollback inside the hour is never re-synchronized, whatever the tolerance.
    rolled = _steps("counterfactual", [(0, 500), (30, 1_000)], lost=60_000)
    assert not resynchronized(curtailed, rolled, "A", 120 * M, tolerance=RESYNC_TOLERANCE)
    assert resynchronized(curtailed, rolled, "A", 90 * M, tolerance=RESYNC_TOLERANCE)
    with pytest.raises(ValueError, match="tolerance"):
        resynchronized(curtailed, within, "A", 120 * M, tolerance=Fraction(1))


def test_the_tolerant_share_counts_pairs_within_one_percent() -> None:
    curtailed = _steps("curtailed", [(0, 1_000), (30, 1_000)])
    counterfactual = _steps("counterfactual", [(0, 0), (30, 990)])
    options = evaluate_windows({1: (0, 10 * M, 200 * M)}, curtailed + counterfactual, ("A",))
    final = options[-1]
    # |A| at 200 min: 1,000 GPUs for 30 min plus 10 GPUs for 170 min.
    assert final.total_abs_gpu_ms == (1_000 * 30 + 10 * 170) * M
    assert (final.share, final.resynchronized_pairs) == (0, 0)
    assert (final.tolerant_share, final.tolerant_pairs) == (1, 1)
