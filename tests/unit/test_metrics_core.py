"""Metrics on hand-written Toy 1 records, so they are checked before any engine runs.

Expected values are the toy oracle's tables (toy instances, Toy 1 and Toy 2), worked by
hand, never output of the code under test.
"""

from collections.abc import Collection
from dataclasses import replace
from fractions import Fraction

import pytest

from fairdr.metrics.core import (
    SENSITIVITY_WINDOW_MS,
    RunMetrics,
    bounded_slowdown,
    charge_audit,
    energy_mj,
    exposure_set,
    gini,
    global_delay,
    isolated_runtime_ms,
    jain,
    nearest_rank,
    observation_audit,
    quota_capped_burden,
    run_metrics,
    tenant_metrics,
    validity,
    window_ends,
)
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import (
    CapViolation,
    ChargeKind,
    DirectCharge,
    JobObservation,
    JobState,
    SimRecords,
    TransitionKind,
    TransitionReason,
    TransitionRecord,
)
from tests.fixtures.toys import toy1, toy2

M = 60_000
S = JobState
R = TransitionReason
TOY1 = toy1()
TENANT = {1: "A", 2: "A", 3: "B", 4: "B"}
GPUS = {1: 4, 2: 4, 3: 8, 4: 8}


def _transition(
    record_id: int, minute: float, job_id: int, change: tuple[S, S, R], power: tuple[int, int]
) -> TransitionRecord:
    before, after, reason = change
    return TransitionRecord(
        record_id=record_id,
        time_ms=int(minute * M),
        kind=TransitionKind.JOB_STATE,
        event_seq=record_id,
        job_id=job_id,
        tenant=TENANT[job_id],
        node_id=None,
        cause_event_id=None,
        state_before=before,
        state_after=after,
        reason=reason,
        allocation_before=(),
        allocation_after=(),
        power_before_w=power[0],
        power_after_w=power[1],
        cap_w=None,
        progress_before_ms=None,
        progress_after_ms=None,
        saved_progress_ms=None,
    )


def _charge(
    record_id: int, job_id: int, kind: ChargeKind, start_min: int, end_min: int
) -> DirectCharge:
    duration = (end_min - start_min) * M
    return DirectCharge(
        record_id=record_id,
        cause_event_id=1,
        job_id=job_id,
        tenant=TENANT[job_id],
        kind=kind,
        interval_start_ms=start_min * M,
        interval_end_ms=end_min * M,
        duration_ms=duration,
        gpus=GPUS[job_id],
        gpu_ms=GPUS[job_id] * duration,
    )


def _observation(
    job_id: int, service_min: int, start_min: int, finish_min: int | None
) -> JobObservation:
    progress = service_min * M
    return JobObservation(
        job_id=job_id,
        tenant=TENANT[job_id],
        gpus=GPUS[job_id],
        state=S.DONE if finish_min is not None else S.RUNNING,
        progress_ms=progress,
        executed_ms=progress,
        rollback_ms=0,
        first_start_ms=start_min * M,
        finish_ms=None if finish_min is None else finish_min * M,
        pending_charges=(),
    )


# Toy 1 under FairDR or throughput-greedy, as tabulated in the curtailed timeline.
TOY1_LOG = SimRecords(
    transitions=(
        _transition(0, 0, 1, (S.NOT_ARRIVED, S.QUEUED, R.ARRIVED), (480, 480)),
        _transition(1, 0, 2, (S.NOT_ARRIVED, S.QUEUED, R.ARRIVED), (480, 480)),
        _transition(2, 0, 3, (S.NOT_ARRIVED, S.QUEUED, R.ARRIVED), (480, 480)),
        _transition(3, 0, 4, (S.NOT_ARRIVED, S.QUEUED, R.ARRIVED), (480, 480)),
        _transition(4, 0, 1, (S.QUEUED, S.RUNNING, R.ADMITTED), (480, 1_320)),
        _transition(5, 0, 2, (S.QUEUED, S.RUNNING, R.ADMITTED), (1_320, 2_160)),
        _transition(6, 0, 3, (S.QUEUED, S.RUNNING, R.ADMITTED), (2_160, 3_840)),
        _transition(
            7, 49, 3, (S.RUNNING, S.CHECKPOINTING, R.SIGNAL_CHECKPOINT_STARTED), (3_840, 2_160)
        ),
        _transition(
            9, 50, 3, (S.CHECKPOINTING, S.PAUSED, R.PAUSED_AFTER_CHECKPOINT), (2_160, 2_160)
        ),
        _transition(10, 50, 4, (S.QUEUED, S.DEFERRED, R.CAP_DEFERRED), (2_160, 2_160)),
        _transition(13, 60, 2, (S.RUNNING, S.DONE, R.COMPLETED), (2_160, 1_320)),
        _transition(
            16, 110, 4, (S.DEFERRED, S.QUEUED, R.DEFERRAL_CLEARED_AT_CAP_END), (1_320, 1_320)
        ),
        _transition(18, 110, 3, (S.PAUSED, S.RESTORING, R.RESUMED), (1_320, 1_320)),
        _transition(20, 112, 3, (S.RESTORING, S.RUNNING, R.RESTORE_COMPLETED), (1_320, 3_000)),
        _transition(21, 120, 1, (S.RUNNING, S.DONE, R.COMPLETED), (3_000, 2_160)),
        _transition(22, 243, 3, (S.RUNNING, S.DONE, R.COMPLETED), (2_160, 480)),
        _transition(23, 243, 4, (S.QUEUED, S.RUNNING, R.ADMITTED), (480, 2_160)),
        _transition(24, 273, 4, (S.RUNNING, S.DONE, R.COMPLETED), (2_160, 480)),
    ),
    # Slices cut at every charge open and close and before the callback at minute 60.
    charges=(
        _charge(8, 3, "signal_checkpoint", 49, 50),
        _charge(11, 3, "pause", 50, 60),
        _charge(12, 4, "defer", 50, 60),
        _charge(14, 3, "pause", 60, 110),
        _charge(15, 4, "defer", 60, 110),
        _charge(17, 3, "pause", 110, 110),
        _charge(19, 3, "restore", 110, 112),
    ),
    violations=(),
)
TOY1_OBSERVED = (
    _observation(1, 120, 0, 120),
    _observation(2, 60, 0, 60),
    _observation(3, 180, 0, 243),
    _observation(4, 30, 243, 273),
)
TOY1_REFERENCE = (
    _observation(1, 120, 0, 120),
    _observation(2, 60, 0, 60),
    _observation(3, 180, 0, 180),
    _observation(4, 30, 180, 210),
)


def _toy1_metrics(exclude: Collection[int] = ()) -> RunMetrics:
    return run_metrics(
        TOY1.jobs,
        TOY1.tenants,
        TOY1.events,
        TOY1.horizon_ms,
        TOY1_REFERENCE,
        TOY1_LOG,
        TOY1_OBSERVED,
        exclude=exclude,
    )


def test_toy1_metrics_match_the_oracle_table() -> None:
    metrics = _toy1_metrics()
    assert metrics.exposure == (1, 2, 3, 4)
    assert metrics.censored == ()
    assert metrics.delay_ms == {1: 0, 2: 0, 3: 63 * M, 4: 63 * M}
    assert metrics.attributed_slowdown == {
        1: 0,
        2: 0,
        3: Fraction(35, 100),
        4: Fraction(21, 10),
    }
    assert metrics.tenant_slowdown == {"A": 0, "B": Fraction(49, 40)}
    assert (metrics.worst_tenant, metrics.worst_slowdown) == ("B", Fraction(49, 40))
    assert metrics.mean_slowdown == Fraction(6125, 10_000)
    assert (metrics.gini, metrics.clipped_tenants) == (1, 0)
    assert (metrics.jain, metrics.jain_total) == (Fraction(1, 2), Fraction(49, 40))
    assert metrics.p95_slowdown == Fraction(21, 10)
    assert metrics.affected_share == Fraction(1, 2)
    assert metrics.p95_affected_slowdown == Fraction(21, 10)
    assert metrics.useful_gpu_ms == 2_400 * M
    assert metrics.useful_ratio == 1
    assert metrics.wasted_gpu_hours == Fraction(4, 10)
    assert metrics.energy_mj == 59_040_000_000
    assert metrics.bounded_slowdown == {1: 1, 2: 1, 3: Fraction(135, 100), 4: Fraction(91, 10)}


def test_toy1_burden_caps_the_ledger_at_quota_but_not_the_direct_sum() -> None:
    metrics = _toy1_metrics()
    assert metrics.direct_gpu_ms == {"A": 0, "B": 59_040_000}
    assert metrics.direct_per_quota_ms == {"A": 0, "B": 123 * M}
    assert metrics.ledger_gpu_ms == {"A": 0, "B": 30_240_000}
    assert metrics.ledger_debt_ms == {"A": 0, "B": 3_780_000}
    assert metrics.attributed_gpu_per_quota_ms == {"A": 0, "B": 126 * M}
    assert metrics.direct_share == {"A": None, "B": Fraction(123, 126)}


def test_toy1_reference_bounded_slowdown_of_j4_is_seven() -> None:
    assert bounded_slowdown(TOY1.jobs[3], 210 * M) == 7


def test_toy1_alternative_plan_has_a_lower_worst_tenant_slowdown() -> None:
    observed = (
        _observation(1, 120, 0, 183),
        _observation(2, 60, 0, 123),
        _observation(3, 180, 0, 180),
        _observation(4, 30, 180, 210),
    )
    metrics = run_metrics(
        TOY1.jobs, TOY1.tenants, TOY1.events, TOY1.horizon_ms, TOY1_REFERENCE, TOY1_LOG, observed
    )
    assert metrics.tenant_slowdown == {"A": Fraction(7875, 10_000), "B": 0}
    assert (metrics.worst_tenant, metrics.mean_slowdown) == ("A", Fraction(39375, 100_000))
    assert metrics.p95_slowdown == Fraction(105, 100)


def test_toy2_dispersion_at_eta_one() -> None:
    values = [Fraction(1, 5), Fraction(3, 50)]
    assert gini(values) == Fraction(7, 13)
    assert jain(values) == Fraction(169, 218)
    assert (gini([Fraction(3, 10), Fraction(0)]), jain([Fraction(3, 10), Fraction(0)])) == (
        1,
        Fraction(1, 2),
    )


def test_toy2_windows_and_feasibility_windows() -> None:
    inputs = toy2()
    # By default each window runs to the next notice or the horizon (H = 1,200 min).
    assert window_ends(inputs.events, inputs.horizon_ms) == {1: 170 * M, 2: 290 * M, 3: 1_200 * M}
    # The 12-hour sensitivity cuts the last window at 360 + 720 = 1,080 min.
    twelve = window_ends(inputs.events, inputs.horizon_ms, window_ms=SENSITIVITY_WINDOW_MS)
    assert twelve == {1: 170 * M, 2: 290 * M, 3: 1_080 * M}
    feasibility = (
        CurtailmentEvent(1, 48_600_000, 50_400_000, 61_200_000, 1),
        CurtailmentEvent(2, 135_000_000, 136_800_000, 147_600_000, 1),
    )
    assert window_ends(feasibility, 782_508_000) == {1: 135_000_000, 2: 782_508_000}
    assert window_ends(feasibility, 782_508_000, window_ms=SENSITIVITY_WINDOW_MS) == {
        1: 104_400_000,
        2: 190_800_000,
    }
    with pytest.raises(ValueError, match="nonnegative integer or None"):
        window_ends(feasibility, 782_508_000, window_ms=-1)


def test_global_delay_handles_finished_unfinished_and_mixed_jobs() -> None:
    def obs(progress: int, finish: int | None) -> JobObservation:
        state = S.DONE if finish is not None else S.PAUSED
        return JobObservation(1, "A", 1, state, progress, progress, 0, 0, finish, ())

    horizon = 1_000
    # Unfinished in both: S cancels, A = P_ref - P_curt.
    assert global_delay([obs(700, None)], [obs(600, None)], horizon) == {1: 100}
    # Finished in the reference only: S = 800, C_curt = 1,000 + 800 - 750.
    assert global_delay([obs(800, 900)], [obs(750, None)], horizon) == {1: 150}
    # Finished in the curtailed run only: curtailment can help.
    assert global_delay([obs(400, None)], [obs(800, 990)], horizon) == {1: -410}
    # A job finishing exactly at the boundary is unfinished with P = S, so C = H.
    assert global_delay([obs(800, 950)], [obs(800, None)], horizon) == {1: 50}
    with pytest.raises(ValueError, match="different service"):
        global_delay([obs(800, 900)], [obs(700, 950)], horizon)
    with pytest.raises(ValueError, match="after the observation horizon"):
        global_delay([obs(800, 1_001)], [obs(800, 900)], horizon)


def test_exposure_needs_arrival_before_a_window_end_and_a_late_reference_finish() -> None:
    event = CurtailmentEvent(1, 100, 200, 300, 0)
    jobs = (
        replace(TOY1.jobs[0], job_id=1, submit_ms=0),
        replace(TOY1.jobs[0], job_id=2, submit_ms=0),
        replace(TOY1.jobs[0], job_id=3, submit_ms=1_000),
        replace(TOY1.jobs[0], job_id=4, submit_ms=10),
    )

    def done(job_id: int, finish: int | None) -> JobObservation:
        return JobObservation(job_id, "A", 4, S.DONE, 1, 1, 0, 0, finish, ())

    reference = (done(1, 100), done(2, 101), done(3, None), done(4, None))
    # Window end is min(300 + W, H) = 1,000: job 3 arrives at it, so it is outside.
    assert exposure_set(jobs, reference, (event,), 1_000) == {2, 4}
    assert exposure_set(jobs, reference, (), 1_000) == frozenset()


def test_quota_cap_is_independent_of_slicing_and_rollback_adds_in_full() -> None:
    merged = (
        _charge(1, 3, "pause", 50, 110),
        _charge(2, 4, "defer", 50, 110),
        replace(_charge(3, 4, "pause", 0, 0), kind="rollback", duration_ms=10, gpu_ms=80),
    )
    expected = {"A": 0, "B": 8 * 60 * M + 80}
    assert quota_capped_burden(merged, TOY1.tenants) == expected
    assert quota_capped_burden((*TOY1_LOG.charges[1:5], merged[2]), TOY1.tenants) == expected


def test_charge_audit_finds_bad_charges_and_record_ids() -> None:
    assert charge_audit(TOY1_LOG) == ()
    bad = replace(TOY1_LOG.charges[0], gpu_ms=1)
    stretched = replace(TOY1_LOG.charges[1], duration_ms=1, gpu_ms=8)
    duplicate = replace(TOY1_LOG.charges[2], record_id=0)
    problems = charge_audit(
        replace(TOY1_LOG, charges=(bad, stretched, duplicate, *TOY1_LOG.charges[3:]))
    )
    assert problems == (
        "charge record IDs do not strictly increase",
        "record IDs repeat across record types",
        "charge 8: gpu_ms differs from gpus * duration_ms",
        "charge 11: interval duration differs from its length",
    )


def test_validity_requires_no_violation_and_conserved_work() -> None:
    horizon = TOY1.horizon_ms
    assert validity(TOY1.jobs, TOY1_LOG, TOY1_OBSERVED, horizon).valid
    violation = CapViolation(99, 1, 50 * M, 51 * M, 2_688, 2_700, 12, 720_000)
    log = replace(TOY1_LOG, violations=(violation,))
    invalid = validity(TOY1.jobs, log, TOY1_OBSERVED, horizon)
    assert (invalid.valid, invalid.violation_count, invalid.excess_mj) == (False, 1, 720_000)
    broken = (replace(TOY1_OBSERVED[0], executed_ms=1), *TOY1_OBSERVED[1:])
    assert observation_audit(TOY1.jobs, broken, horizon) == (
        "job 1: executed time is not progress plus rollback",
    )


def test_energy_rejects_a_broken_power_chain() -> None:
    record = replace(TOY1_LOG.transitions[5], power_before_w=1_000)
    log = replace(TOY1_LOG, transitions=(*TOY1_LOG.transitions[:5], record))
    with pytest.raises(ValueError, match="power chain"):
        energy_mj(log, TOY1.horizon_ms)


def test_small_definitions() -> None:
    values = [Fraction(value) for value in (5, 1, 4, 2, 3)]
    assert nearest_rank(values, 95) == 5
    assert nearest_rank(values, 40) == 2
    assert nearest_rank(values, Fraction(5, 2)) == 1
    periodic = replace(TOY1.jobs[0], service_ms=3_600_000, ckpt_interval_ms=1_800_000)
    assert isolated_runtime_ms(replace(periodic, ckpt_stall_ms=3_600)) == 3_603_600
    assert isolated_runtime_ms(replace(periodic, service_ms=3_600_001, ckpt_stall_ms=1)) == (
        3_600_003
    )
    assert jain([Fraction(0), Fraction(0)]) is None
    assert jain([Fraction(1, 200), Fraction(1, 300)]) is None
    assert gini([Fraction(0), Fraction(0)]) == 0


def test_tenant_rows_cover_every_tenant_even_without_a_finished_exposure_job() -> None:
    rows = tenant_metrics(_toy1_metrics())
    assert [(row.tenant, row.direct_gpu_ms, row.attributed_slowdown) for row in rows] == [
        ("A", 0, 0),
        ("B", 59_040_000, Fraction(49, 40)),
    ]
    assert [row.mean_bounded_slowdown for row in rows] == [1, Fraction(209, 40)]
    # Without J1 and J2, tenant A's exposure set is empty: x_A = 0 and no BSD mean.
    rows = tenant_metrics(_toy1_metrics(exclude={1, 2}))
    assert [(row.tenant, row.mean_bounded_slowdown, row.attributed_slowdown) for row in rows] == [
        ("A", None, 0),
        ("B", Fraction(209, 40), Fraction(49, 40)),
    ]
