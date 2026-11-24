"""Engine coverage for periodic checkpoints, draining, wake and diagnostic holds."""

from dataclasses import dataclass, replace

import pytest

from fairdr.core.engine import (
    EngineInputs,
    InvalidForkError,
    _node_power_raw,
    _power,
    _view,
    create_sim,
    fork,
    observe_jobs,
    records,
    run_until,
    snapshot,
)
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import (
    DirectCharge,
    JobState,
    NodeSpec,
    Perturbation,
    PowerModelSpec,
    TransitionReason,
)
from fairdr.policies.api import Action, CancelPause, ClusterView, Defer, Pause, Resume


@dataclass(frozen=True)
class Passive:
    @property
    def name(self) -> str:
        return "passive"

    def init_state(self, tenants: object) -> tuple[()]:
        return ()

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: tuple[()]
    ) -> tuple[list[Action], tuple[()]]:
        return [], state

    def on_headroom(self, view: ClusterView, state: tuple[()]) -> tuple[list[Action], tuple[()]]:
        return [], state

    def on_charge(self, charge: DirectCharge, state: tuple[()]) -> tuple[()]:
        return state


@dataclass(frozen=True)
class PauseJob(Passive):
    job_id: int = 1

    @property
    def name(self) -> str:
        return "pause-at-notice"

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: tuple[()]
    ) -> tuple[list[Action], tuple[()]]:
        return [Pause(self.job_id)], state

    def on_headroom(self, view: ClusterView, state: tuple[()]) -> tuple[list[Action], tuple[()]]:
        if view.active_event is None:
            return [Resume(job.job_id) for job in view.jobs if job.state is JobState.PAUSED], state
        return [], state


@dataclass(frozen=True)
class ScheduledActions:
    signal_actions: tuple[Action, ...] = ()
    headroom_actions: tuple[tuple[int, tuple[Action, ...]], ...] = ()

    @property
    def name(self) -> str:
        return "scheduled-actions"

    def init_state(self, tenants: object) -> frozenset[str]:
        return frozenset()

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: frozenset[str]
    ) -> tuple[list[Action], frozenset[str]]:
        key = f"signal:{event.event_id}"
        if key in state:
            return [], state
        return list(self.signal_actions), state | {key}

    def on_headroom(
        self, view: ClusterView, state: frozenset[str]
    ) -> tuple[list[Action], frozenset[str]]:
        key = f"headroom:{view.now_ms}"
        if key in state:
            return [], state
        actions = next(
            (scheduled for time, scheduled in self.headroom_actions if time == view.now_ms),
            (),
        )
        return list(actions), state | {key}

    def on_charge(self, charge: DirectCharge, state: frozenset[str]) -> frozenset[str]:
        return state


def _job(
    job_id: int,
    tenant: str,
    *,
    service: int = 100,
    interval: int | None = None,
    stall: int = 0,
    restore: int = 0,
) -> JobSpec:
    return JobSpec(
        job_id,
        tenant,
        "user",
        0,
        service,
        service,
        8,
        1,
        interval,
        stall,
        restore,
        800,
        0,
    )


def _one_job(job: JobSpec, *, events: tuple[CurtailmentEvent, ...] = ()) -> EngineInputs:
    return EngineInputs(
        (job,),
        (TenantSpec(job.tenant, 8, (0,)),),
        (NodeSpec(0, job.tenant, 8),),
        PowerModelSpec(100, 10, 20, 100, 180, 5, False),
        events,
        0,
        1_000,
    )


def test_periodic_checkpoints_count_useful_execution_and_conserve_energy() -> None:
    sim = create_sim(_one_job(_job(1, "A", service=25, interval=10, stall=2)), Passive())
    run_until(sim, 100)
    transitions = records(sim).transitions
    starts = [
        record.time_ms
        for record in transitions
        if record.reason is TransitionReason.PERIODIC_CHECKPOINT_STARTED
    ]
    commits = [
        record.time_ms
        for record in transitions
        if record.reason is TransitionReason.CHECKPOINT_COMMITTED
    ]
    assert starts == [10, 22]
    assert commits == [12, 24]
    job = observe_jobs(sim)[0]
    assert (job.finish_ms, job.executed_ms, job.rollback_ms) == (29, 25, 0)
    assert int(sim._allocated_time[0]) == 29
    assert int(sim._idle_allocated_time[0]) == 4
    check(sim)


def test_pause_aborts_uncommitted_periodic_checkpoint_and_rolls_back() -> None:
    event = CurtailmentEvent(1, 13, 14, 20, 500)
    sim = create_sim(
        _one_job(_job(1, "A", interval=10, stall=5), events=(event,)),
        PauseJob(),
    )
    run_until(sim, 15)
    job = observe_jobs(sim)[0]
    assert (job.state, job.progress_ms, job.rollback_ms) == (JobState.PAUSED, 0, 10)
    assert any(
        charge.kind == "rollback" and charge.duration_ms == 10 for charge in records(sim).charges
    )
    check(sim)


def test_periodic_checkpoint_ending_at_signal_begin_is_reused() -> None:
    event = CurtailmentEvent(1, 9, 12, 20, 500)
    sim = create_sim(
        _one_job(_job(1, "A", interval=8, stall=2), events=(event,)),
        PauseJob(),
    )
    run_until(sim, 11)
    job = observe_jobs(sim)[0]
    assert (job.state, job.progress_ms, job.rollback_ms) == (JobState.PAUSED, 8, 0)
    assert not any(charge.kind == "signal_checkpoint" for charge in records(sim).charges)
    assert any(
        record.time_ms == 10 and record.reason is TransitionReason.PAUSED_AFTER_CHECKPOINT
        for record in records(sim).transitions
    )
    check(sim)


def test_empty_node_drains_then_wakes_for_paused_resume() -> None:
    inputs = EngineInputs(
        (_job(1, "A"), _job(2, "A")),
        (TenantSpec("A", 16, (0, 1)),),
        (NodeSpec(0, "A", 8), NodeSpec(1, "A", 8)),
        PowerModelSpec(100, 10, 10, 100, 180, 5, True),
        (CurtailmentEvent(1, 10, 20, 30, 800),),
        0,
        200,
    )
    sim = create_sim(inputs, PauseJob(job_id=2))
    run_until(sim, 40)
    transitions = records(sim).transitions
    assert [
        (record.reason, record.time_ms, record.node_id)
        for record in transitions
        if record.reason
        in {
            TransitionReason.NODE_DRAINED,
            TransitionReason.WAKE_STARTED,
            TransitionReason.WAKE_COMPLETED,
        }
    ] == [
        (TransitionReason.NODE_DRAINED, 20, 1),
        (TransitionReason.WAKE_STARTED, 30, 1),
        (TransitionReason.WAKE_COMPLETED, 35, 1),
    ]
    assert observe_jobs(sim)[1].state is JobState.RUNNING
    assert _power(sim) == sum(_node_power_raw(sim, index) for index in range(len(sim._nodes)))
    check(sim)


def test_new_tighter_cap_cancels_a_pending_wake() -> None:
    inputs = EngineInputs(
        (_job(1, "A", service=100), replace(_job(2, "A", service=100), submit_ms=20)),
        (TenantSpec("A", 16, (0, 1)),),
        (NodeSpec(0, "A", 8), NodeSpec(1, "A", 8)),
        PowerModelSpec(100, 10, 10, 100, 800, 20, True),
        (
            CurtailmentEvent(1, 5, 10, 20, 740),
            CurtailmentEvent(2, 21, 25, 35, 740),
        ),
        0,
        200,
    )
    sim = create_sim(inputs, Passive())
    run_until(sim, 26)
    node_events = [
        (record.reason, record.time_ms, record.node_id)
        for record in records(sim).transitions
        if record.reason
        in {
            TransitionReason.NODE_DRAINED,
            TransitionReason.WAKE_STARTED,
            TransitionReason.WAKE_CANCELLED,
        }
    ]
    assert node_events == [
        (TransitionReason.NODE_DRAINED, 10, 1),
        (TransitionReason.WAKE_STARTED, 20, 1),
        (TransitionReason.WAKE_CANCELLED, 25, 1),
    ]
    assert observe_jobs(sim)[1].state is JobState.DEFERRED
    check(sim)


def test_multi_hold_offsets_match_each_single_tenant_hold() -> None:
    inputs = EngineInputs(
        (_job(1, "A"), _job(2, "B")),
        (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,))),
        (NodeSpec(0, "A", 8), NodeSpec(1, "B", 8)),
        PowerModelSpec(100, 10, 10, 100, 180, 5, False),
        (),
        0,
        200,
    )
    parent = create_sim(inputs, Passive())
    run_until(parent, 10)
    snap = snapshot(parent)
    multi = fork(
        snap,
        perturb=Perturbation((1, 2), 5, "execution_hold", (0, 3)),
    )
    first = fork(snap, perturb=Perturbation((1,), 5, "execution_hold", (0,)))
    second = fork(snap, perturb=Perturbation((2,), 5, "execution_hold", (3,)))
    for sim in (multi, first, second):
        run_until(sim, 150)
        check(sim)
    multi_jobs = {job.job_id: job for job in observe_jobs(multi)}
    assert multi_jobs[1].finish_ms == observe_jobs(first)[0].finish_ms == 105
    assert multi_jobs[2].finish_ms == observe_jobs(second)[1].finish_ms == 105
    assert [
        (record.reason, record.time_ms, record.job_id)
        for record in records(multi).transitions
        if record.reason in {TransitionReason.HOLD_STARTED, TransitionReason.HOLD_ENDED}
    ] == [
        (TransitionReason.HOLD_STARTED, 10, 1),
        (TransitionReason.HOLD_STARTED, 13, 2),
        (TransitionReason.HOLD_ENDED, 15, 1),
        (TransitionReason.HOLD_ENDED, 18, 2),
    ]


def test_hold_rejects_an_event_window_and_cached_view_invalidates() -> None:
    event = CurtailmentEvent(1, 20, 30, 40, 500)
    sim = create_sim(_one_job(_job(1, "A"), events=(event,)), Passive())
    run_until(sim, 10)
    assert _view(sim) is _view(sim)
    with pytest.raises(InvalidForkError, match="cap-free"):
        fork(
            snapshot(sim),
            perturb=Perturbation((1,), 15, "execution_hold", (0,)),
        )
    old = _view(sim)
    run_until(sim, 11)
    assert _view(sim) is not old


def test_policy_held_head_is_logged_and_can_be_cleared() -> None:
    jobs = (
        _job(1, "A", service=100),
        replace(_job(2, "A", service=20), submit_ms=5, gpus=4),
        replace(_job(3, "A", service=20), submit_ms=6, gpus=1),
    )
    inputs = EngineInputs(
        jobs,
        (TenantSpec("A", 16, (0, 1)),),
        (NodeSpec(0, "A", 8), NodeSpec(1, "A", 8)),
        PowerModelSpec(100, 10, 10, 100, 180, 5, False),
        (CurtailmentEvent(1, 4, 10, 20, 10_000),),
        0,
        200,
    )
    policy = ScheduledActions(headroom_actions=((5, (Defer(2),)), (6, (Resume(2),))))
    sim = create_sim(inputs, policy)
    run_until(sim, 7)
    reasons = [record.reason for record in records(sim).transitions]
    assert TransitionReason.POLICY_DEFERRED in reasons
    assert TransitionReason.HELD_BY_POLICY in reasons
    assert TransitionReason.DEFERRAL_CLEARED_BY_POLICY in reasons
    assert observe_jobs(sim)[1].state is JobState.RUNNING
    check(sim)


def test_cap_deferred_head_reconsiders_after_slots_are_released() -> None:
    jobs = (
        replace(_job(1, "A", service=5), gpus=4),
        replace(_job(2, "A", service=5), gpus=4),
    )
    inputs = EngineInputs(
        jobs,
        (TenantSpec("A", 8, (0,)),),
        (NodeSpec(0, "A", 8),),
        PowerModelSpec(100, 0, 0, 0, 0, 0, False),
        (CurtailmentEvent(1, 0, 0, 20, 320),),
        0,
        30,
    )
    sim = create_sim(inputs, Passive())
    run_until(sim, 11)
    reasons = [record.reason for record in records(sim).transitions]
    assert TransitionReason.CAP_DEFERRED in reasons
    assert TransitionReason.DEFERRAL_RECONSIDERED in reasons
    assert observe_jobs(sim)[1].finish_ms == 10
    check(sim)


def test_pause_plan_cancel_and_too_late_reasons() -> None:
    event = CurtailmentEvent(1, 1, 10, 20, 500)
    cancelled = create_sim(
        _one_job(_job(1, "A", stall=5), events=(event,)),
        ScheduledActions(
            signal_actions=(Pause(1),),
            headroom_actions=((1, (CancelPause(1),)),),
        ),
    )
    run_until(cancelled, 2)
    assert TransitionReason.PLAN_CANCELLED_BY_POLICY in {
        record.reason for record in records(cancelled).transitions
    }

    inputs = EngineInputs(
        (_job(1, "A", stall=5), replace(_job(2, "A", service=5), submit_ms=6, gpus=1)),
        (TenantSpec("A", 16, (0, 1)),),
        (NodeSpec(0, "A", 8), NodeSpec(1, "A", 8)),
        PowerModelSpec(100, 10, 10, 100, 180, 5, False),
        (event,),
        0,
        200,
    )
    too_late = create_sim(
        inputs,
        ScheduledActions(
            signal_actions=(Pause(1),),
            headroom_actions=((6, (CancelPause(1),)),),
        ),
    )
    run_until(too_late, 7)
    assert TransitionReason.CANCEL_TOO_LATE in {
        record.reason for record in records(too_late).transitions
    }
    check(too_late)


def test_restore_interruption_over_power_and_action_rejections_are_reachable() -> None:
    events = (
        CurtailmentEvent(1, 1, 2, 3, 0),
        CurtailmentEvent(2, 4, 5, 6, 0),
    )
    sim = create_sim(
        _one_job(_job(1, "A", stall=0, restore=10), events=events),
        ScheduledActions(
            signal_actions=(Pause(1), Pause(1), Resume(1)),
            headroom_actions=((2, (Resume(1),)), (3, (Pause(1),))),
        ),
    )
    run_until(sim, 7)
    reasons = {record.reason for record in records(sim).transitions}
    assert {
        TransitionReason.PAUSED_DURING_RESTORE,
        TransitionReason.OVER_POWER,
        TransitionReason.DUPLICATE_ACTION,
        TransitionReason.INVALID_STATE,
        TransitionReason.OUTSIDE_EVENT,
    } <= reasons
    check(sim)


def test_defer_rejects_a_job_that_is_not_the_fifo_head() -> None:
    inputs = EngineInputs(
        (
            _job(1, "A", service=100),
            replace(_job(2, "A", service=20), submit_ms=1),
            replace(_job(3, "A", service=20), submit_ms=1),
        ),
        (TenantSpec("A", 8, (0,)),),
        (NodeSpec(0, "A", 8),),
        PowerModelSpec(100, 10, 10, 100, 180, 5, False),
        (CurtailmentEvent(1, 2, 10, 20, 500),),
        0,
        200,
    )
    sim = create_sim(inputs, ScheduledActions(signal_actions=(Defer(3),)))
    run_until(sim, 3)
    assert TransitionReason.NOT_QUEUE_HEAD in {record.reason for record in records(sim).transitions}
    check(sim)


def test_job_released_early_by_a_reused_checkpoint_resumes_only_after_its_deadline() -> None:
    # J1's periodic checkpoint runs 34-36 s and is reused for the pause due at 37 s, so J1
    # is PAUSED at 36 s. A resume requested at 36 s must wait for the 37 s audit.
    inputs = EngineInputs(
        (
            replace(_job(1, "A", service=1_000_000, interval=10_000, stall=2_000), gpus=4),
            replace(_job(2, "A", service=1_000_000), gpus=4),
        ),
        (TenantSpec("A", 8, (0,)),),
        (NodeSpec(0, "A", 8),),
        PowerModelSpec(300, 30, 60, 560, 800, 300_000, False),
        (CurtailmentEvent(1, 30_000, 37_000, 100_000, 2_480),),
        0,
        200_000,
    )
    policy = ScheduledActions(
        signal_actions=(Pause(1),), headroom_actions=((36_000, (Resume(1),)),)
    )
    sim = create_sim(inputs, policy)
    run_until(sim, 36_001)
    assert observe_jobs(sim)[0].state is JobState.PAUSED
    assert [plan.job_id for plan in _view(sim).pause_plans] == [1]
    run_until(sim, 40_000)
    check(sim)
    j1 = [
        (record.time_ms, record.reason)
        for record in records(sim).transitions
        if record.job_id == 1 and record.time_ms >= 36_000
    ]
    assert j1 == [
        (36_000, TransitionReason.PAUSED_AFTER_CHECKPOINT),
        (37_000, TransitionReason.PLAN_DEADLINE_AUDITED),
        (37_000, TransitionReason.RESUMED),
        (37_000, TransitionReason.RESTORE_COMPLETED),
    ]


def test_view_elapsed_is_cumulative_executed_time_including_rolled_back_work() -> None:
    # Ten units run, the uncommitted checkpoint is aborted at 14 and the work rolled back:
    # elapsed counts all ten executed units, not the time spent in the PAUSED state.
    event = CurtailmentEvent(1, 13, 14, 20, 500)
    sim = create_sim(_one_job(_job(1, "A", interval=10, stall=5), events=(event,)), PauseJob())
    run_until(sim, 17)
    job = observe_jobs(sim)[0]
    assert (job.state, job.executed_ms, job.rollback_ms) == (JobState.PAUSED, 10, 10)
    assert _view(sim).jobs[0].elapsed_ms == 10
