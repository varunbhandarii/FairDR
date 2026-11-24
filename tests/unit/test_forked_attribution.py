"""Forked per-event attribution against the hand-solved toy oracles and edge cases.

Expected values are transcribed from the toy instances (attribution tables), never from
the implementation. Times are written in minutes as there and converted here.
"""

from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pytest

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs, create_sim, digest, observe_jobs, run_until
from fairdr.experiments.attribution import AttributionResult, run_attribution, window_checks
from fairdr.metrics.attribution import (
    Window,
    charges_after_window_gpu_ms,
    direct_time_ms,
    event_attribution,
    projected_completion,
    windows,
)
from fairdr.metrics.core import global_delay
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import ChargeKind, DirectCharge, JobObservation, JobState
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import MINUTE_MS, toy1, toy2, toy3

TOY_WINDOW_MS = 720 * MINUTE_MS
"""The toys' attribution window ``W`` of 720 minutes."""


def _scoring(eta: str) -> FairDRConfig:
    return FairDRConfig(
        eta=Decimal(eta), lambda_per_gpu_ms=Decimal("0.000001"), slowdown_floor_ms=10_000
    )


def _run(inputs: EngineInputs, policy: CurtailmentPolicy[Any]) -> AttributionResult:
    return run_attribution(inputs, policy, window_ms=TOY_WINDOW_MS)


def _table(result: AttributionResult) -> dict[tuple[int, int], tuple[int, int, int]]:
    """Nonzero rows as {(event, job): (A, Ddir, I)} in minutes."""
    rows: dict[tuple[int, int], tuple[int, int, int]] = {}
    for record in result.attributions:
        a, d, i = record.attributed_ms, record.direct_ms, record.indirect_ms
        assert a % MINUTE_MS == d % MINUTE_MS == i % MINUTE_MS == 0
        if a or d or i:
            rows[(record.event_id, record.job_id)] = (
                a // MINUTE_MS,
                d // MINUTE_MS,
                i // MINUTE_MS,
            )
    return rows


POLICIES: dict[str, Callable[[], CurtailmentPolicy[Any]]] = {
    "throughput-greedy": lambda: ThroughputGreedy(_scoring("0")),
    "fairdr-eta-0": lambda: FairDR(_scoring("0")),
    "fairdr-eta-1": lambda: FairDR(_scoring("1")),
}


@pytest.mark.parametrize("name", ["throughput-greedy", "fairdr-eta-0", "fairdr-eta-1"])
def test_toy1_attributes_three_minutes_of_indirect_harm_to_j4(name: str) -> None:
    result = _run(toy1(), POLICIES[name]())
    assert [item.window for item in result.windows] == [
        Window(1, 40 * MINUTE_MS, 830 * MINUTE_MS, False)
    ]
    assert _table(result) == {(1, 3): (63, 63, 0), (1, 4): (63, 60, 3)}
    assert {(r.event_id, r.job_id) for r in result.attributions} == {(1, 1), (1, 2), (1, 3), (1, 4)}
    assert result.windows[0].after_window_gpu_ms == 0


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("throughput-greedy", {(1, 1): (60, 60, 0), (2, 1): (60, 60, 0), (3, 1): (60, 60, 0)}),
        ("fairdr-eta-0", {(1, 1): (60, 60, 0), (2, 1): (60, 60, 0), (3, 1): (60, 60, 0)}),
        ("fairdr-eta-1", {(1, 1): (60, 60, 0), (2, 2): (60, 60, 0), (3, 1): (60, 60, 0)}),
    ],
)
def test_toy2_windows_are_clipped_at_the_next_notice(
    name: str, expected: dict[tuple[int, int], tuple[int, int, int]]
) -> None:
    result = _run(toy2(), POLICIES[name]())
    assert [item.window for item in result.windows] == [
        Window(1, 50 * MINUTE_MS, 170 * MINUTE_MS, True),
        Window(2, 170 * MINUTE_MS, 290 * MINUTE_MS, True),
        Window(3, 290 * MINUTE_MS, 1_080 * MINUTE_MS, False),
    ]
    assert _table(result) == expected


def test_toy2_per_event_sum_telescopes_to_the_global_difference() -> None:
    result = _run(toy2(), POLICIES["throughput-greedy"]())
    reference = run_until(
        create_sim(toy2(events=False), ThroughputGreedy(_scoring("0"))), 1_200 * MINUTE_MS
    )
    total = sum(record.attributed_ms for record in result.attributions if record.job_id == 1)
    assert total == 180 * MINUTE_MS
    assert global_delay(observe_jobs(reference), result.observations, 1_200 * MINUTE_MS)[1] == total


@pytest.mark.parametrize("name", ["throughput-greedy", "fairdr-eta-1"])
def test_toy3_keeps_event_one_restore_past_its_window(name: str) -> None:
    result = _run(toy3(), POLICIES[name]())
    assert [item.window for item in result.windows] == [
        Window(1, 50 * MINUTE_MS, 121 * MINUTE_MS, True),
        Window(2, 121 * MINUTE_MS, 600 * MINUTE_MS, True),
    ]
    assert _table(result) == {(1, 1): (63, 63, 0), (2, 1): (65, 65, 0)}
    # E1's restore continues over [121, 124): 3 min x 14 GPUs after the window.
    assert [item.after_window_gpu_ms for item in result.windows] == [3 * 14 * MINUTE_MS, 0]
    # The per-event sum (128 min) is 3 min short of the global difference (131 min).
    reference = run_until(
        create_sim(toy3(events=False), ThroughputGreedy(_scoring("0"))), 600 * MINUTE_MS
    )
    assert sum(r.attributed_ms for r in result.attributions if r.job_id == 1) == 128 * MINUTE_MS
    assert (
        global_delay(observe_jobs(reference), result.observations, 600 * MINUTE_MS)[1]
        == 131 * MINUTE_MS
    )


@pytest.mark.parametrize("toy", [toy1, toy2, toy3])
def test_cuts_do_not_change_the_curtailed_run(toy: Callable[..., EngineInputs]) -> None:
    inputs = toy()
    result = _run(inputs, POLICIES["fairdr-eta-1"]())
    plain = run_until(create_sim(inputs, POLICIES["fairdr-eta-1"]()), inputs.horizon_ms)
    assert result.final_digest == digest(plain)
    assert result.observations == observe_jobs(plain)


def test_window_checks_count_jobs_outside_the_exposure_set() -> None:
    result = _run(toy1(), POLICIES["throughput-greedy"]())
    assert window_checks(result, (1, 2, 3, 4)) == {1: (0, 0)}
    assert window_checks(result, (1, 2)) == {1: (0, 2)}


def _event(event_id: int, notice: int, start: int, end: int) -> CurtailmentEvent:
    return CurtailmentEvent(event_id, notice, start, end, 1_000)


def test_windows_clip_at_the_next_notice_and_the_horizon() -> None:
    events = (_event(2, 500, 600, 700), _event(1, 0, 10, 100))
    # Event 2 ends exactly at the horizon: 700 + 300 = 1,000 is not a clip.
    assert windows(events, 1_000, 300) == (
        Window(1, 0, 400, False),
        Window(2, 500, 1_000, False),
    )
    assert windows(events, 900, 300) == (Window(1, 0, 400, False), Window(2, 500, 900, True))
    assert windows(events, 1_000, 450) == (Window(1, 0, 500, True), Window(2, 500, 1_000, True))
    assert windows((), 1_000, 300) == ()


@pytest.mark.parametrize(
    "events",
    [
        (_event(1, 0, 10, 100), _event(2, 50, 60, 120)),
        (_event(1, 0, 10, 100), _event(1, 200, 210, 300)),
    ],
)
def test_windows_reject_overlapping_or_repeated_events(
    events: tuple[CurtailmentEvent, ...],
) -> None:
    with pytest.raises(ValueError):
        windows(events, 1_000, 300)


def test_windows_reject_a_negative_length() -> None:
    with pytest.raises(ValueError):
        windows((_event(1, 0, 10, 100),), 1_000, -1)


def _observation(job_id: int, progress: int, finish: int | None) -> JobObservation:
    state = JobState.DONE if finish is not None else JobState.RUNNING
    return JobObservation(job_id, "A", 4, state, progress, progress, 0, 0, finish, ())


def test_projected_completion_covers_finished_and_unfinished_jobs() -> None:
    job = toy1().jobs[0]  # J1: 120 min of service, submitted at 0.
    service = job.service_ms
    assert projected_completion(job, _observation(1, service, 500), 600) == 500
    assert projected_completion(job, _observation(1, 1_000, None), 600) == 600 + service - 1_000
    # Ending exactly at t: still pending at the boundary, so C = t.
    assert projected_completion(job, _observation(1, service, None), 600) == 600
    with pytest.raises(ValueError):
        projected_completion(job, _observation(1, service + 1, None), 600)
    with pytest.raises(ValueError):
        projected_completion(job, _observation(1, service, 700), 600)
    with pytest.raises(ValueError):
        projected_completion(job, _observation(2, 0, None), 600)


def _charge(
    kind: ChargeKind, start: int, end: int, *, event: int = 1, duration: int | None = None
) -> DirectCharge:
    length = end - start if duration is None else duration
    return DirectCharge(0, event, 7, "A", kind, start, end, length, 2, 2 * length)


def test_direct_time_clips_slices_and_counts_rollbacks_by_loss_time() -> None:
    charges = (
        _charge("signal_checkpoint", 90, 100),
        _charge("pause", 100, 150),
        _charge("pause", 150, 260),
        _charge("rollback", 120, 120, duration=33),
        _charge("rollback", 200, 200, duration=44),
        _charge("pause", 100, 300, event=2),
    )
    # Window [95, 200): checkpoint 5, pause 50 + 50, the first rollback only.
    assert direct_time_ms(charges, 1, 95, 200) == {7: 5 + 50 + 50 + 33}
    assert direct_time_ms(charges, 2, 95, 200) == {7: 100}
    assert direct_time_ms(charges, 3, 95, 200) == {}
    # After 200: pause [200, 260) x 2 GPUs and the rollback at 200.
    assert charges_after_window_gpu_ms(charges, 1, 200) == 2 * 60 + 2 * 44


def test_event_attribution_rejects_branches_that_disagree_before_the_cut() -> None:
    jobs = toy1().jobs
    window = Window(1, 40 * MINUTE_MS, 830 * MINUTE_MS, False)
    finished = tuple(_observation(job.job_id, job.service_ms, 30 * MINUTE_MS) for job in jobs)
    moved = (_observation(1, jobs[0].service_ms, 35 * MINUTE_MS), *finished[1:])
    assert all(
        r.attributed_ms == 0 for r in event_attribution(jobs, window, finished, finished, {})
    )
    with pytest.raises(ValueError):
        event_attribution(jobs, window, finished, moved, {})
    with pytest.raises(ValueError):
        event_attribution(jobs, window, finished, finished[1:], {})
