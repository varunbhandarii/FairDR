"""Waiting mass, the re-synchronization diagnostic and late accrual on Toy 1 and hand-built
steps."""

from fractions import Fraction

import pytest

from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.api import WaitingRecord
from fairdr.metrics.window import (
    LATE_ACCRUAL_MS,
    RESYNC_TOLERANCE,
    attributed_from_waiting,
    evaluate_windows,
    late_accrual,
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
    # Late accrual over the final 6 h. B's difference is 8 GPUs over [49, 112) and
    # [180, 243). The 1 h and 3 h windows start their span before the cut at 40 min, so all
    # of A is late; at 6 h the span [110, 470) misses [49, 110), 488 GPU-min; at 12 h and
    # the next notice nothing accrues.
    assert [(o.late_abs_gpu_ms // M, o.late_net_gpu_ms // M) for o in options] == [
        (504, 504),
        (1_008, 1_008),
        (520, 520),
        (0, 0),
        (0, 0),
    ]
    assert [o.late_share for o in options] == [1, 1, Fraction(520, 1_008), 0, 0]
    assert [o.late_net_share for o in options] == [o.late_share for o in options]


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


def _branch(
    branch: str,
    levels: list[tuple[int, int]],
    rollbacks: dict[int, int] | None = None,
    tenant: str = "A",
) -> list[WaitingRecord]:
    """Rows from ``(minute, waiting GPUs)`` steps and ``{minute: lost GPU-min}`` rollbacks."""
    lost = rollbacks or {}
    steps = dict(levels)
    rows: list[WaitingRecord] = []
    level = 0
    for time in sorted(steps.keys() | lost.keys()):
        level = steps.get(time, level)
        rows.append(WaitingRecord(1, branch, tenant, time * M, level, lost.get(time, 0) * M))
    return rows


def test_late_accrual_is_zero_once_the_queues_agree_early() -> None:
    assert LATE_ACCRUAL_MS == 6 * HOUR
    # 8 more GPUs wait in the curtailed branch over [0, 60) min; then the queues agree.
    curtailed = _branch("curtailed", [(0, 8), (60, 0)])
    counterfactual = _branch("counterfactual", [(0, 0)])
    assert attributed_from_waiting(curtailed, counterfactual, "A", 600 * M) == 480 * M
    assert late_accrual(curtailed, counterfactual, "A", 600 * M) == 0
    # At T = 420 min the span [60, 420) starts as the difference ends; a minute earlier
    # the difference's last minute is late.
    assert late_accrual(curtailed, counterfactual, "A", 420 * M) == 0
    assert late_accrual(curtailed, counterfactual, "A", 419 * M) == 8 * M
    (option,) = evaluate_windows(
        {1: (0, 0, 600 * M)}, curtailed + counterfactual, ("A",), grid_ms=()
    )
    assert (option.total_abs_gpu_ms, option.late_abs_gpu_ms) == (480 * M, 0)
    assert (option.late_share, option.late_net_share) == (0, 0)


def test_late_accrual_of_a_pair_still_diverging() -> None:
    # 4 more GPUs wait in the curtailed branch through T = 600 min: A is 2,400 GPU-min, of
    # which the final 6 h [240, 600) hold 1,440.
    curtailed = _branch("curtailed", [(0, 10)])
    counterfactual = _branch("counterfactual", [(0, 6)])
    assert attributed_from_waiting(curtailed, counterfactual, "A", 600 * M) == 2_400 * M
    assert late_accrual(curtailed, counterfactual, "A", 600 * M) == 1_440 * M
    rows = curtailed + counterfactual
    (option,) = evaluate_windows({1: (0, 0, 600 * M)}, rows, ("A",), grid_ms=())
    assert (option.late_abs_gpu_ms, option.late_share) == (1_440 * M, Fraction(3, 5))
    assert (option.late_net_gpu_ms, option.late_net_share) == (1_440 * M, Fraction(3, 5))
    # The span can be overridden: the final hour holds 240 GPU-min.
    assert late_accrual(curtailed, counterfactual, "A", 600 * M, span_ms=HOUR) == 240 * M
    (hourly,) = evaluate_windows({1: (0, 0, 600 * M)}, rows, ("A",), grid_ms=(), late_ms=HOUR)
    assert hourly.late_share == Fraction(1, 10)
    with pytest.raises(ValueError, match="span"):
        late_accrual(curtailed, counterfactual, "A", 600 * M, span_ms=0)


def test_rollbacks_in_the_final_span_are_late() -> None:
    # Equal queues. Curtailed rollbacks at 100 min (before T - L = 240), at exactly 240, at
    # 500 and at T = 600 itself, outside [c_e, T); a counterfactual rollback at 400.
    curtailed = _branch("curtailed", [(0, 5)], {100: 30, 240: 20, 500: 7, 600: 1_000})
    counterfactual = _branch("counterfactual", [(0, 5)], {400: 3})
    assert attributed_from_waiting(curtailed, counterfactual, "A", 600 * M) == 54 * M
    assert late_accrual(curtailed, counterfactual, "A", 600 * M) == (20 + 7 - 3) * M
    # A minute later the span [241, 601) drops the rollback at 240 and gains the one at 600.
    assert late_accrual(curtailed, counterfactual, "A", 601 * M) == (7 - 3 + 1_000) * M
    # The last hour [540, 600) holds no rollback, so the pair counts as re-synchronized at
    # T = 600 although 24 GPU-min accrued over the final 6 h.
    assert resynchronized(curtailed, counterfactual, "A", 600 * M)


def test_a_window_shorter_than_the_span_is_wholly_late() -> None:
    # The cut is at 100 min and the difference is 6 GPUs over [100, 200): A is 600 GPU-min.
    curtailed = _branch("curtailed", [(100, 8), (200, 2)])
    counterfactual = _branch("counterfactual", [(100, 2)])
    assert attributed_from_waiting(curtailed, counterfactual, "A", 400 * M) == 600 * M
    # T = 400 puts T - L at 40 min, before the cut; T = 460 puts it on the cut. Either way
    # the late part is the whole of A.
    assert late_accrual(curtailed, counterfactual, "A", 400 * M) == 600 * M
    assert late_accrual(curtailed, counterfactual, "A", 460 * M) == 600 * M
    # From T = 461 the span [101, 461) leaves out the difference's first minute.
    assert late_accrual(curtailed, counterfactual, "A", 461 * M) == 594 * M
    (option,) = evaluate_windows(
        {1: (100 * M, 150 * M, 400 * M)}, curtailed + counterfactual, ("A",), grid_ms=()
    )
    assert (option.late_abs_gpu_ms, option.late_share) == (600 * M, 1)


def test_the_net_late_share_lets_opposite_signs_cancel() -> None:
    # Tenant A waits 3 GPUs more in the curtailed branch through T = 720 min, tenant B 3
    # GPUs less: |A| is 2,160 GPU-min each and the final 6 h hold 1,080 of each sign.
    rows = [
        *_branch("curtailed", [(0, 3)]),
        *_branch("counterfactual", [(0, 0)]),
        *_branch("curtailed", [(0, 0)], tenant="B"),
        *_branch("counterfactual", [(0, 3)], tenant="B"),
    ]
    (option,) = evaluate_windows({1: (0, 0, 720 * M)}, rows, ("A", "B"), grid_ms=())
    assert option.total_abs_gpu_ms == 4_320 * M
    assert (option.late_abs_gpu_ms, option.late_share) == (2_160 * M, Fraction(1, 2))
    assert (option.late_net_gpu_ms, option.late_net_share) == (0, 0)
