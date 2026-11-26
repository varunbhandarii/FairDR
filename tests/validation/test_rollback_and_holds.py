"""Exact monotonicity and linearity checks (validation tests 11 and 13).

11. With a scripted, fixed victim set that runs throughout, a longer notice before the same
    cap start never increases rollback: the signal checkpoint can only become feasible.
13. Execution holds in the cap-free counterfactual: when the unheld, h and 2h branches log
    their changes in the same order, the placebo statistic is exactly linear, Pi(2h) = 2 Pi(h),
    and |Pi| <= h x the GPUs of the tenant's jobs that are unfinished at the hold and
    arrive before T_e (completions are max-plus in their inputs while the order holds, so
    each moves by between 0 and h). Pairs whose order changes are counted as anomalies,
    not failures.
"""

from dataclasses import replace

import pytest
from hypothesis import event, given
from hypothesis import strategies as st

from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.metrics.attribution import projected_completion
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import JobState, NodeSpec, Perturbation, TransitionKind
from fairdr.policies.api import Pause
from tests.fixtures.engine_cases import Scripted
from tests.validation.scenarios import (
    DISPATCHES,
    GPUS_PER_NODE,
    HOUR,
    MINUTE,
    POLICIES,
    POWER,
    Shape,
    instances,
    policy,
    with_dispatch,
)

NOTICES = (0, 1_000, MINUTE, 3 * MINUTE, 10 * MINUTE, 30 * MINUTE, HOUR, 2 * HOUR)
START = 4 * HOUR


@st.composite
def victims(draw: st.DrawFn) -> tuple[EngineInputs, tuple[int, ...]]:
    """Jobs that all start at time 0 on two nodes and run past the cap start."""
    jobs: list[JobSpec] = []
    free = 2 * GPUS_PER_NODE
    for job_id in range(1, draw(st.integers(1, 6)) + 1):
        gpus = draw(st.integers(1, min(4, free)))
        free -= gpus
        service = START + draw(st.integers(1, 600)) * MINUTE
        jobs.append(
            JobSpec(
                job_id,
                "A",
                "u",
                0,
                service,
                service,
                gpus,
                1,
                draw(st.sampled_from((None, 10 * MINUTE, 20 * MINUTE, 45 * MINUTE))),
                draw(st.sampled_from((0, 3_600, MINUTE, 5 * MINUTE, 20 * MINUTE))),
                draw(st.sampled_from((0, 40_000))),
                800,
                0,
            )
        )
        if free == 0:
            break
    chosen = draw(st.lists(st.sampled_from([j.job_id for j in jobs]), min_size=1, unique=True))
    inputs = EngineInputs(
        tuple(jobs),
        (TenantSpec("A", 2 * GPUS_PER_NODE, (0, 1)),),
        (NodeSpec(0, "A", GPUS_PER_NODE), NodeSpec(1, "A", GPUS_PER_NODE)),
        POWER,
        (),
        0,
        40 * HOUR,
    )
    return inputs, tuple(sorted(chosen))


@given(case=victims())
def test_rollback_never_increases_with_a_longer_notice(
    case: tuple[EngineInputs, tuple[int, ...]],
) -> None:
    inputs, chosen = case
    totals = []
    for notice in NOTICES:
        calendar = (CurtailmentEvent(1, START - notice, START, START + HOUR, 10**9),)
        scripted = Scripted(signal=((1, tuple(Pause(job_id) for job_id in chosen)),))
        sim = engine.run_until(
            engine.create_sim(replace(inputs, events=calendar), scripted), START + HOUR
        )
        lost = {job_id: 0 for job_id in chosen}
        for charge in engine.records(sim).charges:
            if charge.kind == "rollback":
                lost[charge.job_id] += charge.duration_ms
        totals.append(lost)
    for shorter, longer in zip(totals, totals[1:], strict=False):
        assert all(longer[job_id] <= shorter[job_id] for job_id in chosen), totals


HOLDS = (1_000, MINUTE, 10 * MINUTE)


def _placebo(
    inputs: EngineInputs, snap: engine.Snapshot, event_id: int, job_id: int, hold: int, end: int
) -> engine.Sim:
    perturb = Perturbation((job_id,), hold, "execution_hold")
    return engine.run_until(engine.fork(snap, drop_event=event_id, perturb=perturb), end)


def _order(sim: engine.Sim, after: int) -> list[tuple[object, ...]]:
    """The window's changes in log order, without the hold's own records."""
    return [
        (r.kind, r.job_id, r.reason, r.state_after)
        for r in engine.records(sim).transitions[after:]
        if r.kind is not TransitionKind.HOLD
    ]


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(Shape(periodic=True)), data=st.data())
def test_hold_effect_is_linear_while_the_order_of_changes_is_unchanged(
    inputs: EngineInputs, name: str, data: st.DataObject, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    chosen = data.draw(st.sampled_from(inputs.events))
    later = [e.notice_ms for e in inputs.events if e.notice_ms > chosen.notice_ms]
    end = min([*later, chosen.end_ms + 6 * HOUR, inputs.horizon_ms])
    sim = engine.run_until(engine.create_sim(inputs, policy(name, inputs)), chosen.notice_ms)
    snap = engine.snapshot(sim)
    prefix = len(engine.records(sim).transitions)
    specs = {job.job_id: job for job in inputs.jobs}
    running = [
        o.job_id
        for o in engine.observe_jobs(sim)
        if o.state is JobState.RUNNING and o.progress_ms < specs[o.job_id].service_ms
    ]
    if not running:
        return
    held = data.draw(st.sampled_from(running))
    # A hold needs a cap-free window: the doubled hold must end by the next event's notice.
    fitting = [h for h in HOLDS if chosen.notice_ms + 2 * h <= min(later, default=end)]
    if not fitting:
        return
    hold = data.draw(st.sampled_from(fitting))
    tenant = specs[held].tenant
    members = [job for job in inputs.jobs if job.tenant == tenant and job.submit_ms < end]
    base = engine.run_until(engine.fork(snap, drop_event=chosen.event_id), end)

    def statistic(branch: engine.Sim, length: int) -> int:
        seen = {o.job_id: o for o in engine.observe_jobs(branch)}
        before = {o.job_id: o for o in engine.observe_jobs(base)}
        moved = sum(
            job.gpus
            * (
                projected_completion(job, seen[job.job_id], end)
                - projected_completion(job, before[job.job_id], end)
            )
            for job in members
        )
        return moved - specs[held].gpus * length

    single = _placebo(inputs, snap, chosen.event_id, held, hold, end)
    double = _placebo(inputs, snap, chosen.event_id, held, 2 * hold, end)
    at_hold = {o.job_id: o for o in engine.observe_jobs(sim)}
    exposed = sum(
        job.gpus
        for job in members
        if job.submit_ms >= chosen.notice_ms or at_hold[job.job_id].finish_ms is None
    )
    if not _order(base, prefix) == _order(single, prefix) == _order(double, prefix):
        event("order changed: anomaly")
        return
    event("order unchanged")
    assert statistic(double, 2 * hold) == 2 * statistic(single, hold)
    assert abs(statistic(single, hold)) <= hold * exposed
