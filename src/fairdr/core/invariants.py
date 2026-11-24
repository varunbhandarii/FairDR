"""Expensive simulator invariant checks for tests and diagnostic runs."""

from __future__ import annotations

import numpy as np

from fairdr.core.engine import _ALLOCATED, Sim, _node_power_raw, _power, _state
from fairdr.model.records import JobState, NodeState


def check(sim: Sim) -> None:
    """Assert allocation, work, clock, record and power conservation invariants."""
    assert 0 <= sim.now_ms <= sim.inputs.horizon_ms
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
        allocated = int(sim._allocated_time[index])
        idle_allocated = int(sim._idle_allocated_time[index])
        assert 0 <= saved <= progress <= job.service_ms
        assert executed == progress + rollback
        assert allocated == executed + idle_allocated
        assert (state is JobState.DONE) == (int(sim._finish[index]) >= 0)
        if state is JobState.DONE:
            assert progress == job.service_ms

    for node_index, node in enumerate(sim._nodes):
        state = tuple(NodeState)[int(sim._node_state[node_index])]
        if state is NodeState.OFF:
            assert not np.any(sim._node_slots[node_index, : node.gpu_count] >= 0)
            assert not np.any(sim._slot_reserved[node_index, : node.gpu_count] >= 0)
        for slot in range(node.gpu_count):
            owner = int(sim._node_slots[node_index, slot])
            if owner >= 0:
                assert (node.node_id, slot) in occupied
                assert occupied[node.node_id, slot] == owner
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
    energy = 0
    for (start, power), (end, _) in zip(sim._power_history, sim._power_history[1:], strict=False):
        energy += power * (end - start)
    if sim._power_history:
        start, power = sim._power_history[-1]
        energy += power * (sim.now_ms - start)
    assert energy == sim.energy_mj
    ids = [record.record_id for record in sim._transitions]
    ids += [record.record_id for record in sim._charges]
    ids += [record.record_id for record in sim._violations]
    assert sorted(ids) == list(range(sim._next_record))


def _node_views(sim: Sim):
    """Build views lazily to keep the public check independent of stored power caches."""
    from fairdr.core.engine import _view

    return _view(sim).nodes
