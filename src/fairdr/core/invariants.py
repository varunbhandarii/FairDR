"""Expensive simulator invariant checks for tests and diagnostic runs.

The log checks replay the transition records from the initial all-ON, empty cluster and
recompute power and GPU-time from that replayed state with their own formulas, so they are
independent of the engine's running power totals and time accumulators.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from fairdr.core.engine import (
    _ALLOCATED,
    Sim,
    _accrue_all,
    _compute_placement,
    _compute_wake_reservation,
    _node_power_raw,
    _placement,
    _power,
    _state,
    _wake_reservation,
)
from fairdr.model.records import (
    Allocation,
    JobState,
    NodeState,
    TransitionKind,
    TransitionReason,
    TransitionRecord,
)

_NODE_AFTER = {
    TransitionReason.NODE_DRAINED: NodeState.OFF,
    TransitionReason.WAKE_STARTED: NodeState.WAKING,
    TransitionReason.WAKE_COMPLETED: NodeState.ON,
    TransitionReason.WAKE_CANCELLED: NodeState.OFF,
}


def check(sim: Sim) -> None:
    """Assert allocation, work, clock, record, reservation and power conservation invariants."""
    _accrue_all(sim)
    assert 0 <= sim.now_ms <= sim.inputs.horizon_ms
    assert type(sim.now_ms) is int
    arrays = [value for value in sim.__dict__.values() if isinstance(value, np.ndarray)]
    assert all(value.dtype.kind in "iub" and not value.flags.writeable for value in arrays)

    occupied: dict[tuple[int, int], int] = {}
    for index, job in enumerate(sim._jobs):
        state = _state(sim, index)
        allocation = sim._allocations[index]
        assert len(allocation) == (job.gpus if state in _ALLOCATED else 0)
        assert len(set(allocation)) == len(allocation)
        for node_id, slot in allocation:
            node_index = sim._node_index[node_id]
            node = sim._nodes[node_index]
            assert node.tenant == job.tenant
            assert 0 <= slot < node.gpu_count
            assert int(sim._node_slots[node_index, slot]) == job.job_id
            assert (node_id, slot) not in occupied
            occupied[node_id, slot] = job.job_id
        progress = int(sim._progress[index])
        saved = int(sim._saved[index])
        executed = int(sim._executed[index])
        rollback = int(sim._rollback[index])
        assert 0 <= saved <= progress <= job.service_ms
        assert executed == progress + rollback
        assert (state is JobState.DONE) == (int(sim._finish[index]) >= 0)
        if state is JobState.DONE:
            assert progress == job.service_ms
        if sim._hold_active[index]:
            assert state is JobState.RUNNING
            assert int(sim._hold_start[index]) <= sim.now_ms < int(sim._hold_until[index])

    for node_index, node in enumerate(sim._nodes):
        state = tuple(NodeState)[int(sim._node_state[node_index])]
        if state is not NodeState.ON:
            assert not np.any(sim._node_slots[node_index, : node.gpu_count] >= 0)
        if state is NodeState.OFF:
            assert not np.any(sim._slot_reserved[node_index, : node.gpu_count] >= 0)
        for slot in range(node.gpu_count):
            owner = int(sim._node_slots[node_index, slot])
            if owner >= 0:
                assert (node.node_id, slot) in occupied
                assert occupied[node.node_id, slot] == owner
    _check_reservations(sim)
    for members, states in (
        (sim._allocated_jobs, _ALLOCATED),
        (sim._paused_jobs, {JobState.PAUSED}),
        (sim._deferred_jobs, {JobState.DEFERRED}),
        (sim._live_jobs, set(JobState) - {JobState.NOT_ARRIVED, JobState.DONE}),
    ):
        assert members == {i for i in range(len(sim._jobs)) if _state(sim, i) in states}
    allocated_gpus = dict.fromkeys(sim._allocated_gpus, 0)
    for index in sim._allocated_jobs:
        allocated_gpus[sim._jobs[index].tenant] += sim._jobs[index].gpus
        assert int(sim._accrued_until[index]) == sim.now_ms
    assert allocated_gpus == sim._allocated_gpus
    # Memoized placements and wake reservations equal a fresh computation.
    for index in sorted(sim._live_jobs - sim._allocated_jobs):
        assert _placement(sim, index) == _compute_placement(sim, index)
        if sim.inputs.power.drain_empty_nodes:
            assert _wake_reservation(sim, index) == _compute_wake_reservation(sim, index)
    actual_nodes = [_node_power_raw(sim, index) for index in range(len(sim._nodes))]
    reserved_nodes = [_node_power_raw(sim, index, True) for index in range(len(sim._nodes))]
    assert actual_nodes == [int(value) for value in sim._node_actual_w]
    assert reserved_nodes == [int(value) for value in sim._node_reserved_w]
    assert (
        _power(sim)
        == sum(actual_nodes)
        == sum(record.actual_power_w for record in _node_views(sim))
    )
    assert _power(sim, True) == sum(reserved_nodes)
    _check_log(sim)
    ids = [record.record_id for record in sim._transitions]
    ids += [record.record_id for record in sim._charges]
    ids += [record.record_id for record in sim._violations]
    assert sorted(ids) == list(range(sim._next_record))


def _check_reservations(sim: Sim) -> None:
    """Every reserved slot belongs to a live pending wake that lists it, and back."""
    waiting = (JobState.QUEUED, JobState.DEFERRED, JobState.PAUSED)
    for job_id, reservation in sim._wake_jobs.items():
        assert _state(sim, sim._job_index[job_id]) in waiting
        assert len(set(reservation)) == len(reservation) == sim._jobs[sim._job_index[job_id]].gpus
        for node_id, slot in reservation:
            assert int(sim._slot_reserved[sim._node_index[node_id], slot]) == job_id
    for node_index, node in enumerate(sim._nodes):
        owners = set()
        for slot in range(node.gpu_count):
            owner = int(sim._slot_reserved[node_index, slot])
            if owner >= 0:
                assert (node.node_id, slot) in sim._wake_jobs.get(owner, ())
                assert int(sim._node_slots[node_index, slot]) == -1
                owners.add(owner)
        state = tuple(NodeState)[int(sim._node_state[node_index])]
        if state is NodeState.WAKING:
            assert owners, f"Waking node {node.node_id} has no pending wake"
        wake_owner = int(sim._wake_reserved_for[node_index])
        assert (wake_owner in owners) if wake_owner >= 0 else not owners


def _facility_w(
    sim: Sim,
    nodes: dict[int, NodeState],
    allocations: dict[int, Allocation],
    states: dict[int, JobState],
) -> int:
    """Actual facility draw from replayed state, by the power model's own formula."""
    model = sim.inputs.power
    slot_draw: dict[int, int] = {}
    for job_id, allocation in allocations.items():
        job = sim._jobs[sim._job_index[job_id]]
        active = (model.gpu_tdp_w * job.active_power_frac_permille + 999) // 1000
        draw = active if states[job_id] is JobState.RUNNING else model.allocated_idle_w
        for node_id, _ in allocation:
            slot_draw[node_id] = slot_draw.get(node_id, 0) + draw - model.bare_idle_w
    total = 0
    for node in sim._nodes:
        state = nodes[node.node_id]
        if state is NodeState.WAKING:
            total += model.waking_node_w
        elif state is NodeState.ON:
            total += (
                model.host_w + node.gpu_count * model.bare_idle_w + slot_draw.get(node.node_id, 0)
            )
    return total


def _check_log(sim: Sim) -> None:
    """Replay the transition log: every record's power before and after, the energy integral,
    and GPU-time conservation per job and per node, against independently replayed state."""
    nodes = {node.node_id: NodeState.ON for node in sim._nodes}
    states = {job.job_id: JobState.NOT_ARRIVED for job in sim._jobs}
    allocations: dict[int, Allocation] = {}
    held: set[int] = set()
    allocated_ms = dict.fromkeys(states, 0)
    executed_ms = dict.fromkeys(states, 0)
    busy_slot_ms = dict.fromkeys(nodes, 0)
    free_slot_ms = dict.fromkeys(nodes, 0)
    dark_slot_ms = dict.fromkeys(nodes, 0)
    power = _facility_w(sim, nodes, allocations, states)
    energy = 0
    clock = 0

    def elapse(until: int) -> None:
        nonlocal energy, clock
        span = until - clock
        assert span >= 0, "Records are out of time order"
        energy += power * span
        busy = dict.fromkeys(nodes, 0)
        for job_id, allocation in allocations.items():
            allocated_ms[job_id] += span
            if states[job_id] is JobState.RUNNING and job_id not in held:
                executed_ms[job_id] += span
            for node_id, _ in allocation:
                busy[node_id] += 1
        for node in sim._nodes:
            busy_slot_ms[node.node_id] += busy[node.node_id] * span
            if nodes[node.node_id] is NodeState.ON:
                free_slot_ms[node.node_id] += (node.gpu_count - busy[node.node_id]) * span
            else:
                dark_slot_ms[node.node_id] += node.gpu_count * span
        clock = until

    for record in _ordered(sim._transitions):
        elapse(record.time_ms)
        assert record.power_before_w == power, f"Record {record.record_id} power_before"
        if record.kind is TransitionKind.JOB_STATE:
            assert record.job_id is not None and record.state_after is not None
            assert record.state_before is states[record.job_id]
            assert record.allocation_before == allocations.get(record.job_id, ())
            states[record.job_id] = record.state_after
            if record.allocation_after:
                allocations[record.job_id] = record.allocation_after
            else:
                allocations.pop(record.job_id, None)
            if record.state_after is not JobState.RUNNING:
                held.discard(record.job_id)
        elif record.kind is TransitionKind.NODE:
            assert record.node_id is not None
            nodes[record.node_id] = _NODE_AFTER[record.reason]
        elif record.reason is TransitionReason.HOLD_STARTED:
            assert record.job_id is not None
            held.add(record.job_id)
        elif record.reason is TransitionReason.HOLD_ENDED and record.job_id is not None:
            held.discard(record.job_id)
        power = _facility_w(sim, nodes, allocations, states)
        assert record.power_after_w == power, f"Record {record.record_id} power_after"
    elapse(sim.now_ms)

    assert energy == sim.energy_mj, "Energy differs from the replayed power integral"
    assert power == _power(sim), "Replayed draw differs from the engine's facility draw"
    for index, job in enumerate(sim._jobs):
        assert states[job.job_id] is _state(sim, index)
        assert allocations.get(job.job_id, ()) == sim._allocations[index]
        assert allocated_ms[job.job_id] == int(sim._allocated_time[index])
        assert executed_ms[job.job_id] == int(sim._executed[index])
        assert allocated_ms[job.job_id] - executed_ms[job.job_id] == int(
            sim._idle_allocated_time[index]
        )
    for node_index, node in enumerate(sim._nodes):
        assert nodes[node.node_id] is tuple(NodeState)[int(sim._node_state[node_index])]
        total = busy_slot_ms[node.node_id] + free_slot_ms[node.node_id] + dark_slot_ms[node.node_id]
        assert total == node.gpu_count * sim.now_ms, f"Node {node.node_id} slot-time"
    usage = dict.fromkeys(sim._tenant_usage, 0)
    for job in sim._jobs:
        usage[job.tenant] += job.gpus * allocated_ms[job.job_id]
    assert usage == sim._tenant_usage


def _ordered(records: Iterable[TransitionRecord]) -> list[TransitionRecord]:
    ordered = list(records)
    assert [record.record_id for record in ordered] == sorted(r.record_id for r in ordered)
    return ordered


def _node_views(sim: Sim):
    """Build views lazily to keep the public check independent of stored power caches."""
    from fairdr.core.engine import _view

    return _view(sim).nodes
