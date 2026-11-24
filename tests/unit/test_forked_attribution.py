"""Forked per-event attribution against the hand-solved toy oracles and edge cases.

Expected values are transcribed from the toy instances (attribution tables), never from
the implementation. Times are written in minutes as there and converted here.
"""

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from typing import Any

import pytest

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs, create_sim, digest, observe_jobs, run_until
from fairdr.experiments.attribution import AttributionResult, run_attribution, window_checks
from fairdr.metrics.api import PlaceboRecord
from fairdr.metrics.attribution import (
    Window,
    charges_after_window_gpu_ms,
    direct_time_ms,
    event_attribution,
    ledger_time_ms,
    projected_completion,
    residual_ms,
    windows,
)
from fairdr.metrics.core import global_delay
from fairdr.metrics.forked import ForkedMetricsCalculator
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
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


Row = tuple[int, int, int, int]


def _table(result: AttributionResult) -> dict[tuple[int, int], Row]:
    """Nonzero rows as {(event, job): (A, Ddir, I, R)} in minutes."""
    rows: dict[tuple[int, int], Row] = {}
    for record in result.attributions:
        values = (record.attributed_ms, record.direct_ms, record.indirect_ms, record.residual_ms)
        assert all(value % MINUTE_MS == 0 for value in values)
        if any(values):
            rows[(record.event_id, record.job_id)] = (
                values[0] // MINUTE_MS,
                values[1] // MINUTE_MS,
                values[2] // MINUTE_MS,
                values[3] // MINUTE_MS,
            )
    return rows


def _headline_minutes(result: AttributionResult, job_id: int) -> Fraction:
    """``sum over e of Ddir + R + I`` for one job, in minutes: ``A*`` with every gate in."""
    return Fraction(
        sum(
            r.direct_ms + r.residual_ms + r.indirect_ms
            for r in result.attributions
            if r.job_id == job_id
        ),
        MINUTE_MS,
    )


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
    assert _table(result) == {(1, 3): (63, 63, 0, 0), (1, 4): (63, 60, 3, 0)}
    assert {(r.event_id, r.job_id) for r in result.attributions} == {(1, 1), (1, 2), (1, 3), (1, 4)}
    assert result.windows[0].after_window_gpu_ms == 0


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        (
            "throughput-greedy",
            {(1, 1): (60, 60, 0, 0), (2, 1): (60, 60, 0, 0), (3, 1): (60, 60, 0, 0)},
        ),
        ("fairdr-eta-0", {(1, 1): (60, 60, 0, 0), (2, 1): (60, 60, 0, 0), (3, 1): (60, 60, 0, 0)}),
        ("fairdr-eta-1", {(1, 1): (60, 60, 0, 0), (2, 2): (60, 60, 0, 0), (3, 1): (60, 60, 0, 0)}),
    ],
)
def test_toy2_windows_are_clipped_at_the_next_notice(
    name: str, expected: dict[tuple[int, int], Row]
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
def test_toy3_carries_event_one_restore_past_its_window_as_a_residual(name: str) -> None:
    result = _run(toy3(), POLICIES[name]())
    assert [item.window for item in result.windows] == [
        Window(1, 50 * MINUTE_MS, 121 * MINUTE_MS, True),
        Window(2, 121 * MINUTE_MS, 600 * MINUTE_MS, True),
    ]
    # E1: Ddir = 2 + 60 + 1; its restore over [121, 124) is in E2's counterfactual too, so it
    # is E1's residual. E2: curtailed in-window ledger 3 + 1 + 60 + 4 = 68 minus the 3 min
    # of E1's restore that its counterfactual also carries, so Ddir = 65.
    assert _table(result) == {(1, 1): (63, 63, 0, 3), (2, 1): (65, 65, 0, 0)}
    assert [item.after_window_gpu_ms for item in result.windows] == [3 * 14 * MINUTE_MS, 0]
    # A alone sums to 128 min; with the residual the headline is the global 131 min.
    reference = run_until(
        create_sim(toy3(events=False), ThroughputGreedy(_scoring("0"))), 600 * MINUTE_MS
    )
    assert sum(r.attributed_ms for r in result.attributions if r.job_id == 1) == 128 * MINUTE_MS
    assert _headline_minutes(result, 1) == 131
    assert (
        global_delay(observe_jobs(reference), result.observations, 600 * MINUTE_MS)[1]
        == 131 * MINUTE_MS
    )


def _toy3_placebos() -> tuple[PlaceboRecord, ...]:
    """Toy 3 placebo pair counts (every Pi = 0): E1 A 19 of 30, B 15; E2 A 19, B 19."""
    e1 = 70 // 5 + 1  # E1's window [50, 121) allows offsets 0 to 70 minutes.
    a1 = [(1, 5 * k) for k in range(e1)] + [(2, 5 * k) for k in range(19 - e1)]
    pairs = (
        [(1, "A", job, offset) for job, offset in a1]
        + [(1, "B", 3, 5 * k) for k in range(e1)]
        + [(2, "A", 2, 5 * k) for k in range(19)]
        + [(2, "B", 3, 5 * k) for k in range(19)]
    )
    return tuple(
        PlaceboRecord(event, tenant, k, job, 0, offset * MINUTE_MS)
        for k, (event, tenant, job, offset) in enumerate(pairs)
    )


@pytest.mark.parametrize("name", ["throughput-greedy", "fairdr-eta-1"])
def test_toy3_gated_metrics_include_the_residual(name: str) -> None:
    inputs = toy3()
    result = _run(inputs, POLICIES[name]())
    reference = observe_jobs(
        run_until(create_sim(toy3(events=False), POLICIES[name]()), inputs.horizon_ms)
    )
    calculator = ForkedMetricsCalculator(
        inputs.jobs, inputs.tenants, inputs.events, inputs.horizon_ms, window_ms=TOY_WINDOW_MS
    )
    forked = calculator.evaluate(
        reference, result.records, result.observations, result.attributions, _toy3_placebos()
    )
    run = forked.run
    assert [(t.event_id, t.tenant, t.placebo_count, t.testable) for t in forked.tests] == [
        (1, "A", 19, True),
        (1, "B", 15, False),
        (2, "A", 19, True),
        (2, "B", 19, True),
    ]
    assert not any(test.gated_in for test in forked.tests)
    assert run.attributed_slowdown == {1: Fraction(131, 300), 2: 0, 3: 0}
    assert run.tenant_slowdown == {"A": Fraction(131, 600), "B": 0}
    assert (run.worst_tenant, run.worst_slowdown) == ("A", Fraction(131, 600))
    assert run.mean_slowdown == Fraction(131, 1_200)
    assert (run.gini, run.jain) == (1, Fraction(1, 2))
    assert (run.p95_slowdown, run.affected_share) == (Fraction(131, 300), Fraction(1, 3))
    assert run.attributed_gpu_per_quota_ms == {"A": 6_877_500, "B": 0}
    assert run.direct_share["A"] == 1


def _long_pause(*, second_event: bool) -> EngineInputs:
    """Tenant A's J1 is paused and J2 takes its node during the cap, holding it to 360 min.

    J1: 8 GPUs, 600 min at 240 W per GPU; J2: 8 GPUs, 300 min at 60 W per GPU, queued
    behind it. Event 1 (50/60/120, 1,000 W) pauses J1 at 60; J2 fits under the cap (720 W)
    and runs 60-360, so J1 stays paused over [60, 360) and finishes at 900 instead of 600.
    ``second_event`` adds a cap that never binds (notice 200), whose window holds the rest
    of the pause.
    """
    base = toy2(events=False)
    first, second = base.jobs[0], base.jobs[1]
    jobs = (
        replace(
            first,
            job_id=1,
            tenant="A",
            gpus=8,
            nodes=1,
            service_ms=600 * MINUTE_MS,
            predicted_service_ms=600 * MINUTE_MS,
            active_power_frac_permille=800,
        ),
        replace(
            second,
            job_id=2,
            tenant="A",
            gpus=8,
            nodes=1,
            service_ms=300 * MINUTE_MS,
            predicted_service_ms=300 * MINUTE_MS,
            active_power_frac_permille=200,
            priority_tier=first.priority_tier,
        ),
    )
    tenants = (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,)))
    nodes = (
        replace(base.nodes[0], node_id=0, tenant="A"),
        replace(base.nodes[0], node_id=1, tenant="B"),
    )
    events = [CurtailmentEvent(1, 50 * MINUTE_MS, 60 * MINUTE_MS, 120 * MINUTE_MS, 1_000)]
    if second_event:
        events.append(CurtailmentEvent(2, 200 * MINUTE_MS, 210 * MINUTE_MS, 230 * MINUTE_MS, 10**9))
    return replace(
        base,
        jobs=jobs,
        tenants=tenants,
        nodes=nodes,
        events=tuple(events),
        horizon_ms=1_000 * MINUTE_MS,
    )


@pytest.mark.parametrize(
    ("second_event", "window_min", "expected"),
    [
        # W = 60: T_1 = 180. Ddir = [60, 180); R = [180, 360) lies in no later window.
        (False, 60, {(1, 1): (120, 120, 0, 180), (1, 2): (-120, 0, -120, 0)}),
        # T_1 = 200 (next notice). R = [200, 360) lies in event 2's window [200, 950), whose
        # counterfactual keeps J1 paused too; event 2 adds nothing (A = Ddir = 0).
        (True, 720, {(1, 1): (140, 140, 0, 160), (1, 2): (-140, 0, -140, 0)}),
    ],
)
def test_a_long_pause_is_recovered_in_full_by_the_residual(
    second_event: bool, window_min: int, expected: dict[tuple[int, int], Row]
) -> None:
    inputs = _long_pause(second_event=second_event)
    result = run_attribution(
        inputs, POLICIES["throughput-greedy"](), window_ms=window_min * MINUTE_MS
    )
    assert _table(result) == expected
    # Direct time plus residual is the whole 300-minute pause, J1's global delay.
    assert sum(r.direct_ms + r.residual_ms for r in result.attributions if r.job_id == 1) == (
        300 * MINUTE_MS
    )
    reference = run_until(
        create_sim(replace(inputs, events=()), POLICIES["throughput-greedy"]()), inputs.horizon_ms
    )
    assert global_delay(observe_jobs(reference), result.observations, inputs.horizon_ms)[1] == (
        300 * MINUTE_MS
    )


def test_back_to_back_events_charge_the_prolonged_pause_to_the_later_event() -> None:
    # Toy 2's jobs; event 2's notice falls on event 1's end, and its admission guard keeps J1
    # paused over [120, 190) under a charge whose cause is still event 1.
    events = (
        CurtailmentEvent(1, 50 * MINUTE_MS, 60 * MINUTE_MS, 120 * MINUTE_MS, 4_080),
        CurtailmentEvent(2, 120 * MINUTE_MS, 130 * MINUTE_MS, 190 * MINUTE_MS, 4_080),
    )
    inputs = replace(toy2(events=False), events=events)
    result = _run(inputs, POLICIES["throughput-greedy"]())
    # Event 2's counterfactual resumes J1 at 120, so the 70 min are event 2's direct time and
    # not event 1's residual.
    assert _table(result) == {(1, 1): (60, 60, 0, 0), (2, 1): (70, 70, 0, 0)}
    assert [item.after_window_gpu_ms for item in result.windows] == [16 * 70 * MINUTE_MS, 0]
    assert _headline_minutes(result, 1) == 130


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


def test_ledger_time_clips_slices_and_counts_rollbacks_by_loss_time() -> None:
    charges = (
        _charge("signal_checkpoint", 90, 100),
        _charge("pause", 100, 150),
        _charge("pause", 150, 260),
        _charge("rollback", 120, 120, duration=33),
        _charge("rollback", 200, 200, duration=44),
        _charge("pause", 100, 300, event=2),
    )
    # Window [95, 200): checkpoint 5, pause 50 + 50, the first rollback only.
    assert ledger_time_ms(charges, 95, 200, cause_event_id=1) == {7: 5 + 50 + 50 + 33}
    assert ledger_time_ms(charges, 95, 200, cause_event_id=2) == {7: 100}
    assert ledger_time_ms(charges, 95, 200, cause_event_id=3) == {}
    assert ledger_time_ms(charges, 95, 200) == {7: 5 + 50 + 50 + 33 + 100}
    # After 200: pause [200, 260) x 2 GPUs and the rollback at 200.
    assert charges_after_window_gpu_ms(charges, 1, 200) == 2 * 60 + 2 * 44


def test_direct_time_nets_out_the_counterfactual_ledger_of_any_cause() -> None:
    curtailed = (_charge("pause", 100, 160, event=1), _charge("restore", 160, 170, event=1))
    # The counterfactual carries event 1's pause only to 130.
    counterfactual = (_charge("pause", 100, 130, event=1),)
    assert direct_time_ms(curtailed, counterfactual, 120, 300) == {7: (40 + 10) - 10}
    assert direct_time_ms(curtailed, curtailed, 120, 300) == {}
    assert direct_time_ms(counterfactual, curtailed, 120, 300) == {7: -40}


def test_residual_counts_time_outside_later_windows_and_time_later_counterfactuals_carry() -> None:
    plan = (Window(1, 0, 100, True), Window(2, 200, 300, True), Window(3, 400, 500, False))
    charges = (
        _charge("pause", 50, 120, event=1),
        _charge("pause", 120, 350, event=1),  # sliced at 120; [100, 350) is after T_1
        _charge("rollback", 150, 150, event=1, duration=7),  # in no later window
        _charge("rollback", 250, 250, event=1, duration=9),  # inside window 2
        _charge("pause", 410, 420, event=2),  # another cause: never event 1's residual
    )
    counterfactual = {
        2: (
            _charge("pause", 200, 260, event=1),
            _charge("rollback", 250, 250, event=1, duration=5),
        ),
        3: (),
    }
    # After T_1 = 100: [100, 200) and [300, 350) lie in no later window (100 + 50), the
    # rollback at 150 counts (7); inside window 2, [200, 300) counts only where the
    # counterfactual also holds it, [200, 260) (60), and the rollback at 250 up to 5.
    assert residual_ms(charges, 1, plan, counterfactual, 1_000) == {7: 100 + 50 + 7 + 60 + 5}
    assert residual_ms(charges, 3, plan, counterfactual, 1_000) == {}
    with pytest.raises(ValueError):
        residual_ms(charges, 1, plan, {2: ()}, 1_000)


def test_event_attribution_rejects_branches_that_disagree_before_the_cut() -> None:
    jobs = toy1().jobs
    window = Window(1, 40 * MINUTE_MS, 830 * MINUTE_MS, False)
    finished = tuple(_observation(job.job_id, job.service_ms, 30 * MINUTE_MS) for job in jobs)
    moved = (_observation(1, jobs[0].service_ms, 35 * MINUTE_MS), *finished[1:])
    assert all(
        r.attributed_ms == 0 for r in event_attribution(jobs, window, finished, finished, {}, {})
    )
    with pytest.raises(ValueError):
        event_attribution(jobs, window, finished, moved, {}, {})
    with pytest.raises(ValueError):
        event_attribution(jobs, window, finished, finished[1:], {}, {})
    with pytest.raises(ValueError):
        event_attribution(jobs, window, finished, finished, {}, {1: -1})
