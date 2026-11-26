"""Exact attribution identities (validation tests 1 to 4).

1. In an uncongested cluster no job waits behind another, so the indirect delay is zero
   and every job's attributed delay equals its direct delay.
2. A single job's attributed delay equals its pause, signal-checkpoint stall, restore and
   rollback. With periodic checkpoints on, the identity holds after adding the change in
   periodic stall: a signal checkpoint restarts the periodic countdown, and periodic stall
   is never a direct charge.
3. The waiting-mass identity: a tenant's GPU-weighted attributed delay at any ``T`` equals
   the integral from the cut to ``T`` of the difference in its waiting GPUs between the
   branches, plus the GPU-weighted difference in rolled-back service.
4. With one event whose window reaches the horizon, the per-event attribution equals the
   global difference against the zero-event reference.
"""

from dataclasses import replace

import hypothesis
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.attribution import projected_completion
from fairdr.metrics.core import all_charges, global_delay
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import JobState, NodeSpec, TransitionReason
from tests.validation.scenarios import (
    DISPATCHES,
    GPUS_PER_NODE,
    HOUR,
    MINUTE,
    POLICIES,
    POWER,
    WAITING,
    Shape,
    idle_floor_w,
    instances,
    policy,
    rollback_ms,
    state_spans,
    time_in,
    with_dispatch,
)

UNCONGESTED = Shape(tenant_gpu_cap=GPUS_PER_NODE)
"""Each tenant's jobs fit on one of its nodes together, so nothing ever queues."""
LONG_WINDOW_MS = 40 * HOUR


def _quiet(inputs: EngineInputs) -> EngineInputs:
    """Move every arrival inside an event's notice-to-end interval to the event's end, where
    the cap has already ended (CAP_END precedes ARRIVAL at one instant)."""
    jobs = []
    for job in inputs.jobs:
        submit = job.submit_ms
        for event in inputs.events:
            if event.notice_ms <= submit < event.end_ms:
                submit = event.end_ms
        jobs.append(replace(job, submit_ms=submit))
    return replace(inputs, jobs=tuple(sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))))


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(UNCONGESTED).map(_quiet))
def test_uncongested_cluster_has_no_indirect_delay(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    result = run_attribution(inputs, policy(name, inputs))
    for record in result.attributions:
        assert record.indirect_ms == 0, record
        assert record.attributed_ms == record.direct_ms


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(UNCONGESTED))
def test_uncongested_indirect_delay_is_the_wait_behind_a_deferred_queue_head(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    """With arrivals during an event, the engine defers and charges only a tenant's FIFO
    head; jobs behind it wait QUEUED and uncharged (under EASY ``reserved`` some backfill
    around it instead). That wait is the whole indirect delay."""
    inputs = with_dispatch(inputs, dispatch)
    result = run_attribution(inputs, policy(name, inputs))
    sim = engine.create_sim(inputs, policy(name, inputs))
    tenant_of = {job.job_id: job.tenant for job in inputs.jobs}
    for item in result.windows:
        window = item.window
        engine.run_until(sim, window.cut_ms)
        snap = engine.snapshot(sim)
        spans = {
            label: state_spans(engine.records(branch), window.end_ms)
            for label, branch in (
                ("curtailed", engine.run_until(engine.restore(snap), window.end_ms)),
                (
                    "counterfactual",
                    engine.run_until(engine.fork(snap, drop_event=window.event_id), window.end_ms),
                ),
            )
        }
        queued = frozenset((JobState.QUEUED,))
        for record in (r for r in result.attributions if r.event_id == window.event_id):
            waits = {
                label: time_in(
                    spans[label].get(record.job_id, []), queued, window.cut_ms, window.end_ms
                )
                for label in spans
            }
            assert waits["counterfactual"] == 0
            assert record.indirect_ms == waits["curtailed"], record
            if record.indirect_ms:
                hypothesis.event("queued behind a deferred head")
            # Every queued instant falls while another job of the tenant is cap-deferred.
            deferred = [
                (low, high)
                for job_id, job_spans in spans["curtailed"].items()
                if job_id != record.job_id and tenant_of[job_id] == record.tenant
                for low, high, state in job_spans
                if state is JobState.DEFERRED
            ]
            for low, high, state in spans["curtailed"].get(record.job_id, []):
                if state is JobState.QUEUED and max(low, window.cut_ms) < min(high, window.end_ms):
                    covered = sum(
                        max(0, min(high, b, window.end_ms) - max(low, a, window.cut_ms))
                        for a, b in _merged(deferred)
                    )
                    assert covered == min(high, window.end_ms) - max(low, window.cut_ms)


def test_reserved_backfills_a_short_follower_around_a_deferred_head() -> None:
    """The cap admits one GPU but not a full node: the wide head is deferred to the event's
    end. Under ``blocked`` its short follower waits behind it; under ``reserved`` the
    follower starts at once and ends before the head's reservation."""
    head = JobSpec(1, "A", "u0", HOUR, HOUR, HOUR, 8, 1, None, 0, 0, 800, 0, HOUR)
    follower = JobSpec(
        2, "A", "u1", HOUR + 1_000, 10 * MINUTE, 10 * MINUTE, 1, 1, None, 0, 0, 800, 0, 10 * MINUTE
    )
    quiet = EngineInputs(
        (head, follower),
        (TenantSpec("A", GPUS_PER_NODE, (0,)),),
        (NodeSpec(0, "A", GPUS_PER_NODE),),
        POWER,
        (),
        0,
        20 * HOUR,
        "easy",
    )
    event = CurtailmentEvent(1, 30 * MINUTE, 30 * MINUTE, 150 * MINUTE, idle_floor_w(quiet) + 400)
    starts = {}
    for dispatch in ("easy", "easy-reserved"):
        inputs = with_dispatch(replace(quiet, events=(event,)), dispatch)
        sim = engine.run_until(engine.create_sim(inputs, policy("fairdr", inputs)), 20 * HOUR)
        starts[dispatch] = {o.job_id: o.first_start_ms for o in engine.observe_jobs(sim)}
    assert starts["easy"] == {1: 150 * MINUTE, 2: 210 * MINUTE}
    assert starts["easy-reserved"] == {1: 150 * MINUTE, 2: HOUR + 1_000}


def _merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for low, high in sorted(spans):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def _single_job(
    service_ms: int, interval_ms: int | None, stall_ms: int, restore_ms: int, submit_ms: int
) -> EngineInputs:
    job = JobSpec(
        1,
        "A",
        "u",
        submit_ms,
        service_ms,
        service_ms,
        4,
        1,
        interval_ms,
        stall_ms,
        restore_ms,
        800,
        0,
    )
    tenant = TenantSpec("A", GPUS_PER_NODE, (0,))
    node = NodeSpec(0, "A", GPUS_PER_NODE)
    return EngineInputs((job,), (tenant,), (node,), POWER, (), 0, 30 * HOUR)


@st.composite
def single_jobs(draw: st.DrawFn, periodic: bool) -> EngineInputs:
    """One four-GPU job on one node and one event; a target below the node's draw with the
    job running (560 + 4 x 240 + 4 x 30 W) pauses it."""
    inputs = _single_job(
        draw(st.integers(10, 600)) * MINUTE + draw(st.integers(0, 59_999)),
        draw(st.sampled_from((10, 30, 45))) * MINUTE if periodic else None,
        draw(st.sampled_from((0, 3_600, 90_000))),
        draw(st.sampled_from((0, 40_000))),
        draw(st.integers(0, 60)) * MINUTE,
    )
    events = []
    time = draw(st.integers(0, 300))
    for event_id in (1,):
        notice = time * MINUTE
        start = notice + draw(st.sampled_from((0, 1, 10, 30))) * MINUTE
        end = start + draw(st.integers(5, 180)) * MINUTE
        events.append(CurtailmentEvent(event_id, notice, start, end, draw(st.integers(700, 1_700))))
        time = end // MINUTE + draw(st.integers(0, 60))
    return replace(inputs, events=tuple(events))


def _periodic_stall_ms(sim: engine.Sim, start_ms: int, end_ms: int) -> int:
    """Time spent in periodic checkpoints inside ``[start_ms, end_ms)``."""
    log = engine.records(sim)
    total, begun = 0, None
    for record in log.transitions:
        if record.job_id != 1 or record.state_after is None:
            continue
        if record.reason is TransitionReason.PERIODIC_CHECKPOINT_STARTED:
            begun = record.time_ms
        elif begun is not None and record.state_before is JobState.CHECKPOINTING:
            total += max(0, min(record.time_ms, end_ms) - max(begun, start_ms))
            begun = None
    if begun is not None:
        total += max(0, end_ms - max(begun, start_ms))
    return total


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=single_jobs(periodic=False))
def test_single_job_delay_is_its_pause_stall_restore_and_rollback(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    result = run_attribution(inputs, policy(name, inputs), window_ms=inputs.horizon_ms)
    charges = all_charges(result.records, result.observations)
    (row,) = result.attributions
    by_kind = dict.fromkeys(("pause", "signal_checkpoint", "restore", "rollback", "defer"), 0)
    for charge in charges:
        by_kind[charge.kind] += charge.duration_ms
    # The window reaches the horizon and the counterfactual has no charge at all.
    assert row.attributed_ms == sum(by_kind.values()) == row.direct_ms, (row, by_kind)
    assert row.indirect_ms == 0


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", ["fairdr", "throughput-greedy", "round-robin-burden"])
@given(inputs=single_jobs(periodic=True))
def test_single_job_with_periodic_checkpoints_adds_the_change_in_periodic_stall(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    result = run_attribution(inputs, policy(name, inputs), window_ms=inputs.horizon_ms)
    (row,) = result.attributions
    (event,) = inputs.events
    sim = engine.run_until(engine.create_sim(inputs, policy(name, inputs)), event.notice_ms)
    snap = engine.snapshot(sim)
    curtailed = engine.run_until(engine.restore(snap), inputs.horizon_ms)
    counterfactual = engine.run_until(
        engine.fork(snap, drop_event=event.event_id), inputs.horizon_ms
    )
    extra = _periodic_stall_ms(curtailed, event.notice_ms, inputs.horizon_ms) - (
        _periodic_stall_ms(counterfactual, event.notice_ms, inputs.horizon_ms)
    )
    hypothesis.event("periodic stall changed" if extra else "periodic stall unchanged")
    assert row.indirect_ms == extra, (row, extra)


TIMES = (HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR)


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(Shape(periodic=True, drain=True)), data=st.data())
def test_waiting_mass_identity_at_several_cut_offs(
    inputs: EngineInputs, name: str, data: st.DataObject, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    event = data.draw(st.sampled_from(inputs.events))
    later = [e.notice_ms for e in inputs.events if e.notice_ms > event.notice_ms]
    last = min([*later, inputs.horizon_ms])
    sim = engine.run_until(engine.create_sim(inputs, policy(name, inputs)), event.notice_ms)
    snap = engine.snapshot(sim)
    for offset in TIMES:
        end = min(event.notice_ms + offset, last)
        branches = {
            "curtailed": engine.run_until(engine.restore(snap), end),
            "counterfactual": engine.run_until(engine.fork(snap, drop_event=event.event_id), end),
        }
        completion: dict[str, dict[int, int]] = {}
        waiting: dict[str, dict[int, int]] = {}
        lost: dict[str, dict[int, int]] = {}
        for label, branch in branches.items():
            observed = {o.job_id: o for o in engine.observe_jobs(branch)}
            completion[label] = {
                job.job_id: projected_completion(job, observed[job.job_id], end)
                for job in inputs.jobs
                if job.submit_ms < end
            }
            spans = state_spans(engine.records(branch), end)
            waiting[label] = {
                job_id: time_in(job_spans, WAITING, event.notice_ms, end)
                for job_id, job_spans in spans.items()
            }
            lost[label] = rollback_ms(engine.records(branch).charges, event.notice_ms, end)
        for tenant in inputs.tenants:
            members = [j for j in inputs.jobs if j.tenant == tenant.tenant and j.submit_ms < end]
            attributed = sum(
                job.gpus
                * (completion["curtailed"][job.job_id] - completion["counterfactual"][job.job_id])
                for job in members
            )
            mass = sum(
                job.gpus
                * (
                    waiting["curtailed"].get(job.job_id, 0)
                    - waiting["counterfactual"].get(job.job_id, 0)
                    + lost["curtailed"].get(job.job_id, 0)
                    - lost["counterfactual"].get(job.job_id, 0)
                )
                for job in members
            )
            assert attributed == mass, (tenant.tenant, offset)


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(Shape(periodic=True, drain=True, events=(1, 1))))
def test_one_event_window_to_the_horizon_equals_the_global_difference(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    result = run_attribution(inputs, policy(name, inputs), window_ms=inputs.horizon_ms)
    (item,) = result.windows
    assert item.window.end_ms == inputs.horizon_ms
    reference = engine.run_until(
        engine.create_sim(replace(inputs, events=()), policy(name, inputs)), inputs.horizon_ms
    )
    expected = global_delay(engine.observe_jobs(reference), result.observations, inputs.horizon_ms)
    per_event = {record.job_id: record.attributed_ms for record in result.attributions}
    assert {job_id: per_event.get(job_id, 0) for job_id in expected} == expected
