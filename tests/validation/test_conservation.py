"""Exact conservation and validity checks (validation tests 9, 10 and 12).

9. Little's law per tenant over [0, H]: the integral of the tenant's jobs in system (by
   count and by GPUs) equals the sum of their sojourns ``min(f_j, H) - a_j``.
10. No tenant ever holds more GPUs than its quota, and no GPU slot holds two jobs.
12. A target below the idle floor of a cluster whose nodes cannot drain is a cap violation
    and makes the run invalid.
"""

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.metrics.core import validity
from fairdr.model.records import JobState, TransitionKind
from tests.validation.scenarios import (
    DISPATCHES,
    POLICIES,
    Shape,
    idle_floor_w,
    instances,
    run,
    state_spans,
    time_in,
    with_dispatch,
)

IN_SYSTEM = frozenset(set(JobState) - {JobState.NOT_ARRIVED, JobState.DONE})
FULL = Shape(periodic=True, drain=True)


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(FULL))
def test_littles_law_per_tenant(inputs: EngineInputs, name: str, dispatch: str) -> None:
    inputs = with_dispatch(inputs, dispatch)
    sim = run(inputs, name)
    horizon = inputs.horizon_ms
    spans = state_spans(engine.records(sim), horizon)
    observed = {o.job_id: o for o in engine.observe_jobs(sim)}
    for tenant in inputs.tenants:
        jobs = [job for job in inputs.jobs if job.tenant == tenant.tenant]
        in_system = {
            job.job_id: time_in(spans.get(job.job_id, []), IN_SYSTEM, 0, horizon) for job in jobs
        }
        sojourn = {
            job.job_id: min(observed[job.job_id].finish_ms or horizon, horizon) - job.submit_ms
            for job in jobs
        }
        assert in_system == sojourn
        assert sum(job.gpus * in_system[job.job_id] for job in jobs) == sum(
            job.gpus * sojourn[job.job_id] for job in jobs
        )


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(FULL))
def test_running_gpus_never_exceed_quota(inputs: EngineInputs, name: str, dispatch: str) -> None:
    inputs = with_dispatch(inputs, dispatch)
    sim = run(inputs, name)
    quota = {tenant.tenant: tenant.quota_gpus for tenant in inputs.tenants}
    owner = {node.node_id: node.tenant for node in inputs.nodes}
    tenant_of = {job.job_id: job.tenant for job in inputs.jobs}
    held: dict[int, tuple[tuple[int, int], ...]] = {}
    for record in engine.records(sim).transitions:
        if record.kind is not TransitionKind.JOB_STATE or record.job_id is None:
            continue
        held[record.job_id] = record.allocation_after
        slots = [slot for allocation in held.values() for slot in allocation]
        assert len(slots) == len(set(slots)), record
        used: dict[str, int] = {}
        for job_id, allocation in held.items():
            assert all(owner[node] == tenant_of[job_id] for node, _ in allocation)
            used[tenant_of[job_id]] = used.get(tenant_of[job_id], 0) + len(allocation)
        assert all(used[name] <= quota[name] for name in used), record


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(Shape(periodic=True, events=(1, 1))), below=st.integers(1, 2_000))
def test_target_below_the_idle_floor_is_an_invalid_run(
    inputs: EngineInputs, name: str, below: int, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    (event,) = inputs.events
    target = max(0, idle_floor_w(inputs) - below)
    inputs = replace(inputs, events=(replace(event, target_w=target),))
    sim = run(inputs, name)
    log = engine.records(sim)
    assert log.violations
    assert all(v.cause_event_id == event.event_id and v.target_w == target for v in log.violations)
    # The cap is breached from its start to its end: even an idle cluster draws the floor.
    assert log.violations[0].start_ms == event.start_ms
    assert log.violations[-1].end_ms == event.end_ms
    verdict = validity(inputs.jobs, log, engine.observe_jobs(sim), inputs.horizon_ms)
    assert not verdict.valid and verdict.violation_count == len(log.violations)
    assert verdict.excess_mj >= below * (event.end_ms - event.start_ms)
