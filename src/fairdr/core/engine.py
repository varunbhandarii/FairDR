"""Deterministic heap-based discrete-event simulator for curtailment of GPU clusters."""

from __future__ import annotations

import bisect
import copy
import dataclasses
import functools
import hashlib
import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel

from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import (
    Allocation,
    CapViolation,
    ChargeKind,
    DirectCharge,
    EventKind,
    JobAllocationView,
    JobObservation,
    JobState,
    NodeSpec,
    NodeState,
    NodeView,
    PausePlanView,
    Perturbation,
    PowerModelSpec,
    SimRecords,
    TransitionKind,
    TransitionReason,
    TransitionRecord,
)
from fairdr.policies.api import (
    Action,
    CancelPause,
    ClusterView,
    CompletionObservation,
    CurtailmentPolicy,
    Defer,
    JobView,
    Pause,
    Resume,
    TenantUsageView,
)
from fairdr.policies.backfill import (
    DeferredReservation,
    corrected_estimate,
    deferred_start,
    earliest_start,
    scheduler_estimate,
    wake_bound,
)

IntArray = NDArray[np.int64]
HeapEntry = tuple[int, int, int, int, int, int]
_JOB_STATES = tuple(JobState)
_NODE_STATES = tuple(NodeState)
_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))
_LIVE = frozenset(set(JobState) - {JobState.NOT_ARRIVED, JobState.DONE})
_CODE_BY_STATE = {state: code for code, state in enumerate(_JOB_STATES)}
_RUNNING_CODE = _CODE_BY_STATE[JobState.RUNNING]
_CLASSES = tuple(
    (
        state in _ALLOCATED,
        state is JobState.PAUSED,
        state is JobState.DEFERRED,
        state in _LIVE,
    )
    for state in _JOB_STATES
)
"""Per state code: allocated, paused, deferred and live, the job-index sets it joins."""


@dataclass(frozen=True, slots=True)
class EngineInputs:
    """Everything a run consumes, materialized before time zero. The engine draws nothing."""

    jobs: tuple[JobSpec, ...]
    tenants: tuple[TenantSpec, ...]
    nodes: tuple[NodeSpec, ...]
    power: PowerModelSpec
    events: tuple[CurtailmentEvent, ...]
    resume_ramp_ms: int
    horizon_ms: int
    dispatch: Literal["fifo", "easy"] = "fifo"
    deferred_backfill: Literal["blocked", "reserved"] = "blocked"


@dataclass(frozen=True, slots=True)
class _Plan:
    job_id: int
    event_id: int
    deadline_ms: int
    checkpoint_begin_ms: int | None
    generation: int


class Sim:
    """Opaque mutable engine state, including policy state, heap, and counters."""

    now_ms: int

    def __init__(self, inputs: EngineInputs, policy: CurtailmentPolicy[Any]) -> None:
        self.inputs, self.policy = inputs, policy
        self.policy_state = policy.init_state(inputs.tenants)
        self.now_ms = self.energy_mj = 0
        self._jobs = tuple(sorted(inputs.jobs, key=lambda value: value.job_id))
        self._nodes = tuple(sorted(inputs.nodes, key=lambda value: value.node_id))
        self._job_index = {job.job_id: i for i, job in enumerate(self._jobs)}
        self._node_index = {node.node_id: i for i, node in enumerate(self._nodes)}
        n = len(self._jobs)
        self._state = _array(n, _sc(JobState.NOT_ARRIVED))
        self._state_enter = _array(n)
        self._progress = _array(n)
        self._saved = _array(n)
        self._executed = _array(n)
        self._rollback = _array(n)
        self._allocated_time = _array(n)
        self._idle_allocated_time = _array(n)
        self._first_start = _array(n, -1)
        self._finish = _array(n, -1)
        self._generation = _array(n)
        self._plan_generation = _array(n)
        self._checkpoint_end = _array(n, -1)
        self._pending_checkpoint = _array(n, -1)
        self._checkpoint_signal_event = _array(n, -1)
        self._pause_deadline = _array(n, -1)
        self._pause_event = _array(n, -1)
        self._pause_time = _array(n, -1)
        self._hold_start = _array(n, -1)
        self._hold_until = _array(n, -1)
        self._hold_active = _array(n)
        self._hold_generation = _array(n)
        # Time up to which an allocated job's progress, executed, allocated and idle times
        # have been accrued; they are brought up to date only when read or when the job's
        # accrual mode changes. Not digested: digest() accrues first.
        self._accrued_until = _array(n)
        width = max((node.gpu_count for node in self._nodes), default=0)
        self._node_slots = np.full((len(self._nodes), width), -2, dtype="<i8")
        for i, node in enumerate(self._nodes):
            self._node_slots[i, : node.gpu_count] = -1
        self._node_slots.flags.writeable = False
        self._slot_reserved = np.full((len(self._nodes), width), -2, dtype="<i8")
        for i, node in enumerate(self._nodes):
            self._slot_reserved[i, : node.gpu_count] = -1
        self._slot_reserved.flags.writeable = False
        self._node_state = _array(len(self._nodes), _nc(NodeState.ON))
        self._node_generation = _array(len(self._nodes))
        self._wake_reserved_for = _array(len(self._nodes), -1)
        self._allocations: list[Allocation] = [() for _ in self._jobs]
        empty_draws = [
            inputs.power.host_w + node.gpu_count * inputs.power.bare_idle_w for node in self._nodes
        ]
        self._node_actual_w = np.asarray(empty_draws, dtype="<i8")
        self._node_actual_w.flags.writeable = False
        self._node_reserved_w = np.asarray(empty_draws, dtype="<i8")
        self._node_reserved_w.flags.writeable = False
        self._actual_w = sum(empty_draws)
        self._reserved_w = self._actual_w
        self._heap: list[HeapEntry] = []
        self._next_seq = self._arrival_cursor = 0
        self._arrivals: tuple[tuple[int, int, int, int, int], ...] = ()
        self._dispatch_times: set[int] = set()
        self._in_dispatch = False
        self._event_seq = -1
        self._events = {event.event_id: event for event in inputs.events}
        self._announced: int | None = None
        self._active: int | None = None
        self._dropped: set[int] = set()
        self._noticed: set[int] = set()
        self._plans: dict[int, _Plan] = {}
        self._policy_deferred: dict[int, bool] = {}
        self._wake_jobs: dict[int, Allocation] = {}
        self._resume_requests: list[int] = []
        self._tenant_waiting: dict[str, list[int]] = {
            tenant.tenant: [] for tenant in inputs.tenants
        }
        self._completions: list[CompletionObservation] = []
        self._tenant_usage = {tenant.tenant: 0 for tenant in inputs.tenants}
        self._allocated_gpus = {tenant.tenant: 0 for tenant in inputs.tenants}
        self._tenant_order = tuple(
            sorted((tenant.tenant for tenant in inputs.tenants), key=lambda name: name.encode())
        )
        # Per-tenant counter of changes to its nodes' states, slots and reservations, and
        # memos of each job's placement and wake reservation at a counter value.
        self._tenant_version = {tenant.tenant: 0 for tenant in inputs.tenants}
        self._placement_memo: dict[int, tuple[int, Allocation | None]] = {}
        self._wake_memo: dict[int, tuple[int, Allocation | None]] = {}
        self._open_charges: dict[int, tuple[ChargeKind, int, int]] = {}
        self._transitions: list[TransitionRecord] = []
        self._charges: list[DirectCharge] = []
        self._violations: list[CapViolation] = []
        self._next_record = 0
        self._violation: tuple[int, int, int, int, int] | None = None
        self._version = 0
        self._view_cache_version = -1
        self._view_cache: ClusterView | None = None
        # Job indices by state class, kept by _change, so per-timestamp work scales with
        # the jobs involved rather than with every job of the run.
        self._allocated_jobs: set[int] = set()
        self._paused_jobs: set[int] = set()
        self._deferred_jobs: set[int] = set()
        self._live_jobs: set[int] = set()
        self._heap_scanned = 0
        # Chained BLAKE2b over the records folded so far, in record_id order, and how many
        # transitions, charges and violations it covers; the inputs' digest is memoized.
        self._log_hash = bytes(32)
        self._log_cursor: tuple[int, int, int] = (0, 0, 0)
        self._identity: bytes | None = None


class Snapshot:
    """Isolated snapshot of all state that affects continuation."""

    def __init__(self, state: Sim) -> None:
        self._state, self.now_ms = state, state.now_ms


class InvalidInputError(ValueError):
    """Input violates an engine invariant."""


class InvalidActionError(ValueError):
    """Policy returned a structurally invalid action."""


class InvalidForkError(ValueError):
    """The requested intervention cannot be applied at this snapshot."""


def _array(size: int, value: int = 0) -> IntArray:
    result = np.full(size, value, dtype="<i8")
    result.flags.writeable = False
    return result


class _write:
    """Make the given columns writable inside a ``with`` block (a plain class: the generator
    form of contextmanager cost more than the writes it guards on hot paths)."""

    __slots__ = ("arrays",)

    def __init__(self, *arrays: IntArray) -> None:
        self.arrays = arrays

    def __enter__(self) -> None:
        for array in self.arrays:
            array.flags.writeable = True

    def __exit__(self, *_: object) -> None:
        for array in self.arrays:
            array.flags.writeable = False


def _sc(state: JobState) -> int:
    return _JOB_STATES.index(state)


def _state(sim: Sim, index: int) -> JobState:
    return _JOB_STATES[int(sim._state[index])]


def _nc(state: NodeState) -> int:
    return _NODE_STATES.index(state)


def _nstate(sim: Sim, index: int) -> NodeState:
    return _NODE_STATES[int(sim._node_state[index])]


def _integer(name: str, value: object, minimum: int = 0) -> int:
    if (
        type(value) is not int
        or cast(int, value) < minimum
        or cast(int, value) > np.iinfo(np.int64).max
    ):
        raise InvalidInputError(f"{name} must be an int64 integer >= {minimum}")
    return cast(int, value)


def _validate(inputs: EngineInputs) -> None:
    _integer("horizon_ms", inputs.horizon_ms, 1)
    _integer("resume_ramp_ms", inputs.resume_ramp_ms)
    if inputs.resume_ramp_ms:
        raise NotImplementedError("Only resume_ramp_ms = 0 is supported")
    if inputs.dispatch not in ("fifo", "easy"):
        raise InvalidInputError("dispatch must be 'fifo' or 'easy'")
    if inputs.deferred_backfill not in ("blocked", "reserved"):
        raise InvalidInputError("deferred_backfill must be 'blocked' or 'reserved'")
    if inputs.deferred_backfill == "reserved" and inputs.dispatch != "easy":
        raise InvalidInputError("deferred_backfill 'reserved' needs EASY dispatch")
    power = inputs.power
    for name in (
        "gpu_tdp_w",
        "bare_idle_w",
        "allocated_idle_w",
        "host_w",
        "waking_node_w",
        "wake_ms",
    ):
        _integer(name, getattr(power, name))
    if not power.bare_idle_w <= power.allocated_idle_w <= power.gpu_tdp_w:
        raise InvalidInputError("Require bare idle <= allocated idle <= GPU TDP")
    if type(power.drain_empty_nodes) is not bool:
        raise InvalidInputError("drain_empty_nodes must be boolean")
    tenants = {value.tenant: value for value in inputs.tenants}
    if not tenants or len(tenants) != len(inputs.tenants) or any(not name for name in tenants):
        raise InvalidInputError("Tenant names must be nonempty and unique")
    nodes = {value.node_id: value for value in inputs.nodes}
    if len(nodes) != len(inputs.nodes):
        raise InvalidInputError("Node IDs must be unique")
    owned: set[int] = set()
    for tenant in inputs.tenants:
        _integer("quota_gpus", tenant.quota_gpus, 1)
        if len(set(tenant.node_ids)) != len(tenant.node_ids):
            raise InvalidInputError("Tenant node IDs must be unique")
        capacity = 0
        for node_id in tenant.node_ids:
            node = nodes.get(node_id)
            if node is None or node.tenant != tenant.tenant or node_id in owned:
                raise InvalidInputError("Node ownership and tenant partitions disagree")
            capacity += _integer("gpu_count", node.gpu_count, 1)
            owned.add(node_id)
        if capacity != tenant.quota_gpus:
            raise InvalidInputError("Tenant quota must equal partition capacity")
    if owned != set(nodes):
        raise InvalidInputError("Every node must belong to exactly one tenant")
    if len({node.gpu_count for node in nodes.values()}) > 1:
        raise InvalidInputError("Every node must have the same GPU count")
    seen: set[int] = set()
    for job in inputs.jobs:
        _integer("job_id", job.job_id)
        if job.job_id in seen:
            raise InvalidInputError("Job IDs must be unique")
        seen.add(job.job_id)
        tenant = tenants.get(job.tenant)
        if tenant is None:
            raise InvalidInputError("Job names an unknown tenant")
        for name, minimum in (
            ("submit_ms", 0),
            ("service_ms", 1),
            ("predicted_service_ms", 1),
            ("gpus", 1),
            ("nodes", 1),
            ("ckpt_stall_ms", 0),
            ("restore_ms", 0),
            ("active_power_frac_permille", 0),
            ("priority_tier", 0),
        ):
            _integer(name, getattr(job, name), minimum)
        if job.submit_ms >= inputs.horizon_ms or job.gpus > tenant.quota_gpus:
            raise InvalidInputError("Job must arrive before the horizon and fit its partition")
        if job.ckpt_interval_ms is not None:
            _integer("ckpt_interval_ms", job.ckpt_interval_ms, 1)
        if job.scheduler_estimate_ms is not None:
            _integer("scheduler_estimate_ms", job.scheduler_estimate_ms, 1)
        if job.active_power_frac_permille > 1000:
            raise InvalidInputError("Active power fraction must be <= 1000 permille")
    ordered = sorted(inputs.events, key=lambda value: (value.notice_ms, value.event_id))
    seen.clear()
    for event in ordered:
        for name in ("event_id", "notice_ms", "start_ms", "end_ms", "target_w"):
            _integer(name, getattr(event, name))
        if event.event_id in seen or not event.notice_ms <= event.start_ms < event.end_ms:
            raise InvalidInputError("Events need unique IDs and valid notice/start/end times")
        seen.add(event.event_id)
        if event.end_ms >= inputs.horizon_ms:
            raise InvalidInputError("Event must end before the horizon")
    if any(b.notice_ms < a.end_ms for a, b in zip(ordered, ordered[1:], strict=False)):
        raise InvalidInputError("Event notice-to-end intervals must not overlap")


def create_sim(inputs: EngineInputs, policy: CurtailmentPolicy[Any]) -> Sim:
    """Validate inputs, schedule calendar events and arrivals, and bind the policy.

    Without events no head is ever DEFERRED, so ``deferred_backfill`` cannot act: an
    event-free run takes the default, and its digest is the same under either setting."""
    _validate(inputs)
    if not inputs.events and inputs.deferred_backfill != "blocked":
        inputs = dataclasses.replace(inputs, deferred_backfill="blocked")
    sim = Sim(inputs, policy)
    for event in sorted(inputs.events, key=lambda value: (value.notice_ms, value.event_id)):
        _push(sim, event.notice_ms, EventKind.NOTICE, event.event_id, cause=event.event_id)
        _push(sim, event.start_ms, EventKind.CAP_START, event.event_id, cause=event.event_id)
        _push(sim, event.end_ms, EventKind.CAP_END, event.event_id, cause=event.event_id)
    arrivals = []
    for index, job in enumerate(sim._jobs):
        seq = sim._next_seq
        sim._next_seq += 1
        arrivals.append((job.submit_ms, int(EventKind.ARRIVAL), job.job_id, seq, index))
    sim._arrivals = tuple(sorted(arrivals))
    return sim


def _push(
    sim: Sim, time_ms: int, kind: EventKind, entity: int, *, generation: int = 0, cause: int = -1
) -> None:
    if type(time_ms) is not int:
        raise TypeError("Event times must be Python integers")
    if time_ms < sim.now_ms:
        raise RuntimeError("Cannot schedule an event in the past")
    heapq.heappush(sim._heap, (time_ms, int(kind), entity, sim._next_seq, generation, cause))
    sim._next_seq += 1


def _request_dispatch(sim: Sim) -> None:
    if sim._in_dispatch or sim.now_ms in sim._dispatch_times:
        return
    sim._dispatch_times.add(sim.now_ms)
    _push(sim, sim.now_ms, EventKind.DISPATCH, -1)


def _invalidate(sim: Sim) -> None:
    sim._version += 1
    sim._view_cache_version = -1
    sim._view_cache = None


_CALENDAR_KINDS = frozenset(
    int(kind) for kind in (EventKind.NOTICE, EventKind.CAP_START, EventKind.CAP_END)
)
_JOB_KINDS = frozenset(
    int(kind)
    for kind in (
        EventKind.JOB_END,
        EventKind.CHECKPOINT_END,
        EventKind.RESTORE_END,
        EventKind.PERIODIC_CHECKPOINT_BEGIN,
    )
)
_PLAN_KINDS = frozenset(
    int(kind) for kind in (EventKind.SIGNAL_CHECKPOINT_BEGIN, EventKind.PAUSE_DEADLINE)
)
_KIND_BY_PRIORITY = {int(kind): kind for kind in EventKind}


def _live(sim: Sim, entry: HeapEntry) -> bool:
    time, priority, entity, _, generation, cause = entry
    if priority in _JOB_KINDS:
        index = sim._job_index.get(entity)
        return index is not None and int(sim._generation[index]) == generation
    if priority == EventKind.DISPATCH:
        return time in sim._dispatch_times
    if priority in _CALENDAR_KINDS:
        return entity not in sim._dropped
    if priority == EventKind.WAKE_END:
        index = sim._node_index.get(entity)
        return index is not None and int(sim._node_generation[index]) == generation
    if priority == EventKind.HOLD_END:
        index = sim._job_index.get(entity)
        return index is not None and int(sim._hold_generation[index]) == generation
    if priority in _PLAN_KINDS:
        plan = sim._plans.get(entity)
        return plan is not None and plan.generation == generation and plan.event_id == cause
    return False


def _clean_heap(sim: Sim) -> None:
    while sim._heap and not _live(sim, sim._heap[0]):
        heapq.heappop(sim._heap)
    # Scan for compaction only once the heap has doubled since the last scan, so the cost
    # is amortized; stale entries never change the pop order, only memory.
    if len(sim._heap) >= max(1000, 2 * sim._heap_scanned):
        live = [entry for entry in sim._heap if _live(sim, entry)]
        if len(sim._heap) - len(live) > len(live):
            sim._heap = live
            heapq.heapify(sim._heap)
        sim._heap_scanned = len(sim._heap)


def _next_key(sim: Sim) -> tuple[int, int, int, int] | None:
    _clean_heap(sim)
    heap_key = sim._heap[0][:4] if sim._heap else None
    arrival = (
        sim._arrivals[sim._arrival_cursor][:4] if sim._arrival_cursor < len(sim._arrivals) else None
    )
    if heap_key is None:
        return arrival
    if arrival is None:
        return heap_key
    return min(heap_key, arrival)


def _pop(
    sim: Sim, key: tuple[int, int, int, int] | None = None
) -> tuple[EventKind, int, int, int, int]:
    """Pop the next event; ``key`` is its key when the caller has just computed it."""
    if key is None:
        key = _next_key(sim)
    assert key is not None
    if sim._arrival_cursor < len(sim._arrivals) and sim._arrivals[sim._arrival_cursor][:4] == key:
        _, _, job_id, seq, index = sim._arrivals[sim._arrival_cursor]
        sim._arrival_cursor += 1
        return EventKind.ARRIVAL, job_id, seq, 0, index
    time, priority, entity, seq, generation, cause = heapq.heappop(sim._heap)
    assert time == sim.now_ms
    return _KIND_BY_PRIORITY[priority], entity, seq, generation, cause


def run_until(sim: Sim, t_ms: int) -> Sim:
    """Advance to ``t_ms``, leaving events exactly at that time pending."""
    if type(t_ms) is not int or t_ms < sim.now_ms or t_ms > sim.inputs.horizon_ms:
        raise ValueError("t_ms must be an integer between now and the horizon")
    while (key := _next_key(sim)) is not None and key[0] < t_ms:
        _advance(sim, key[0])
        while (key := _next_key(sim)) is not None and key[0] == sim.now_ms:
            kind, entity, seq, generation, cause = _pop(sim, key)
            sim._event_seq = seq
            _handle(sim, kind, entity, generation, cause)
        _audit_cap(sim)
    _advance(sim, t_ms)
    sim._event_seq = -1
    return sim


def _advance(sim: Sim, target: int) -> None:
    elapsed = target - sim.now_ms
    if elapsed <= 0:
        return
    actual = _power(sim)
    sim.energy_mj += actual * elapsed
    if sim._violation is not None:
        event_id, start, cap, peak, energy = sim._violation
        sim._violation = (
            event_id,
            start,
            cap,
            max(peak, actual),
            energy + max(0, actual - cap) * elapsed,
        )
    # Per-job times accrue lazily (_accrue); tenant usage accrues by allocated GPU count.
    for tenant, gpus in sim._allocated_gpus.items():
        if gpus:
            sim._tenant_usage[tenant] += gpus * elapsed
    sim.now_ms = target
    _invalidate(sim)


def _accrue(sim: Sim, index: int) -> None:
    """Bring job ``index``'s progress, executed, allocated and idle-allocated time up to now.

    A job accrues only while allocated, at one rate per mode: RUNNING without an active hold
    makes progress; checkpointing, restoring and held time is idle. Every mode change and
    every read of these columns accrues first, so the values equal eager accrual."""
    if index not in sim._allocated_jobs:
        return
    span = sim.now_ms - int(sim._accrued_until[index])
    if span <= 0:
        return
    with _write(
        sim._progress,
        sim._executed,
        sim._allocated_time,
        sim._idle_allocated_time,
        sim._accrued_until,
    ):
        sim._allocated_time[index] += span
        if int(sim._state[index]) == _RUNNING_CODE and not sim._hold_active[index]:
            sim._progress[index] += span
            sim._executed[index] += span
            if sim._progress[index] > sim._jobs[index].service_ms:
                raise RuntimeError("Job progress exceeded service")
        else:
            sim._idle_allocated_time[index] += span
        sim._accrued_until[index] = sim.now_ms


def _accrue_all(sim: Sim) -> None:
    for index in sorted(sim._allocated_jobs):
        _accrue(sim, index)


def _handle(sim: Sim, kind: EventKind, entity: int, generation: int, cause: int) -> None:
    handler = _HANDLERS.get(kind)
    if handler is None:
        raise RuntimeError(f"Unsupported event {kind.name}")
    handler(sim, entity, cause)


def _run_dispatch(sim: Sim) -> None:
    sim._dispatch_times.discard(sim.now_ms)
    _dispatch(sim)


_HANDLERS: dict[EventKind, Callable[[Sim, int, int], None]] = {
    EventKind.ARRIVAL: lambda sim, entity, cause: _arrival(sim, cause),
    EventKind.JOB_END: lambda sim, entity, cause: _job_end(sim, entity),
    EventKind.CHECKPOINT_END: lambda sim, entity, cause: _checkpoint_end(sim, entity, cause),
    EventKind.RESTORE_END: lambda sim, entity, cause: _restore_end(sim, entity),
    EventKind.WAKE_END: lambda sim, entity, cause: _wake_end(sim, entity),
    EventKind.HOLD_END: lambda sim, entity, cause: _hold_event(sim, entity, cause),
    EventKind.CAP_END: lambda sim, entity, cause: _cap_end(sim, entity),
    EventKind.NOTICE: lambda sim, entity, cause: _notice(sim, entity),
    EventKind.SIGNAL_CHECKPOINT_BEGIN: lambda sim, entity, cause: _checkpoint_begin(
        sim, entity, cause
    ),
    EventKind.PAUSE_DEADLINE: lambda sim, entity, cause: _pause_deadline(sim, entity, cause),
    EventKind.CAP_START: lambda sim, entity, cause: _cap_start(sim, entity),
    EventKind.PERIODIC_CHECKPOINT_BEGIN: lambda sim, entity, cause: _periodic_checkpoint_begin(
        sim, entity
    ),
    EventKind.DISPATCH: lambda sim, entity, cause: _run_dispatch(sim),
}


def _arrival(sim: Sim, index: int) -> None:
    if _state(sim, index) is JobState.NOT_ARRIVED:
        _change(sim, index, JobState.QUEUED, TransitionReason.ARRIVED)
        sim._tenant_waiting[sim._jobs[index].tenant].append(index)
        _invalidate(sim)
        _request_dispatch(sim)


def _schedule_predictions(sim: Sim, index: int) -> None:
    remaining = sim._jobs[index].service_ms - int(sim._progress[index])
    if remaining <= 0:
        _job_end(sim, sim._jobs[index].job_id)
        return
    _push(
        sim,
        sim.now_ms + remaining,
        EventKind.JOB_END,
        sim._jobs[index].job_id,
        generation=int(sim._generation[index]),
    )
    interval = sim._jobs[index].ckpt_interval_ms
    if interval is None:
        return
    # A checkpoint already due (a hold froze the job at or past its interval) begins now;
    # dropping it would leave the job without periodic checkpoints for the rest of its run.
    until_checkpoint = max(0, interval - int(sim._progress[index] - sim._saved[index]))
    if until_checkpoint < remaining:
        _push(
            sim,
            sim.now_ms + until_checkpoint,
            EventKind.PERIODIC_CHECKPOINT_BEGIN,
            sim._jobs[index].job_id,
            generation=int(sim._generation[index]),
        )


def _job_end(sim: Sim, job_id: int) -> None:
    index = sim._job_index[job_id]
    if _state(sim, index) is not JobState.RUNNING:
        return
    _cancel_hold(sim, index)
    allocation, power_before = sim._allocations[index], _power(sim)
    with _write(sim._finish, sim._generation):
        sim._finish[index] = sim.now_ms
        sim._generation[index] += 1
    _release(sim, index)
    _change(
        sim,
        index,
        JobState.DONE,
        TransitionReason.COMPLETED,
        allocation_before=allocation,
        power_before=power_before,
    )
    _drain_empty(sim)
    if job_id in sim._plans:
        _drop_plan(sim, index, TransitionReason.PLAN_DROPPED_JOB_DONE)
    _close_charge(sim, index)
    job = sim._jobs[index]
    sim._completions.append(
        CompletionObservation(
            job.job_id, job.tenant, sim.now_ms, job.predicted_service_ms, job.service_ms
        )
    )
    _invalidate(sim)
    _request_dispatch(sim)


def _notice(sim: Sim, event_id: int) -> None:
    event = sim._events[event_id]
    sim._noticed.add(event_id)
    sim._announced = event_id
    _invalidate(sim)
    _nonjob(sim, TransitionReason.EVENT_ANNOUNCED, cause=event_id)
    _cut_charges(sim)
    actions, state = sim.policy.on_signal(_view(sim), event, sim.policy_state)
    sim.policy_state = state
    sim._completions.clear()
    _invalidate(sim)
    _actions(sim, actions)
    _request_dispatch(sim)


def _cap_start(sim: Sim, event_id: int) -> None:
    sim._announced, sim._active = None, event_id
    _invalidate(sim)
    _nonjob(sim, TransitionReason.CAP_STARTED, cause=event_id)
    # Drain first, as the notice-time admission guard projected; then cancel pending wakes
    # only while reserved draw still exceeds the target, and drain what they released.
    _drain_empty(sim)
    if _cancel_wakes_for_cap(sim):
        _drain_empty(sim)
    _request_dispatch(sim)


def _cap_end(sim: Sim, event_id: int) -> None:
    _close_violation(sim)
    sim._active = None
    _invalidate(sim)
    _nonjob(sim, TransitionReason.CAP_ENDED, cause=event_id)
    for job_id, plan in list(sim._plans.items()):
        if plan.event_id == event_id:
            _drop_plan(sim, sim._job_index[job_id], TransitionReason.PLAN_DROPPED_AT_CAP_END)
    for index in sorted(sim._deferred_jobs):
        job = sim._jobs[index]
        if _state(sim, index) is JobState.DEFERRED:
            _close_charge(sim, index)
            sim._policy_deferred.pop(job.job_id, None)
            _change(
                sim,
                index,
                JobState.QUEUED,
                TransitionReason.DEFERRAL_CLEARED_AT_CAP_END,
                cause=event_id,
            )
    paused = sorted((int(sim._pause_time[i]), sim._jobs[i].job_id) for i in sim._paused_jobs)
    for _, job_id in paused:
        if job_id not in sim._resume_requests:
            sim._resume_requests.append(job_id)
    _request_dispatch(sim)


def _checkpoint_begin(sim: Sim, job_id: int, event_id: int) -> None:
    index = sim._job_index[job_id]
    plan = sim._plans.get(job_id)
    if plan is None or plan.event_id != event_id:
        return
    if _state(sim, index) is JobState.CHECKPOINTING:
        if 0 <= sim._checkpoint_end[index] <= plan.deadline_ms:
            with _write(sim._checkpoint_signal_event):
                sim._checkpoint_signal_event[index] = event_id
            _invalidate(sim)
        return
    if _state(sim, index) is not JobState.RUNNING:
        return
    _cancel_hold(sim, index)
    stall = sim._jobs[index].ckpt_stall_ms
    _change(
        sim,
        index,
        JobState.CHECKPOINTING,
        TransitionReason.SIGNAL_CHECKPOINT_STARTED,
        cause=event_id,
    )
    _open_charge(sim, index, "signal_checkpoint", event_id)
    with _write(
        sim._pending_checkpoint,
        sim._checkpoint_end,
        sim._checkpoint_signal_event,
        sim._generation,
    ):
        sim._pending_checkpoint[index] = sim._progress[index]
        sim._checkpoint_end[index] = sim.now_ms + stall
        sim._checkpoint_signal_event[index] = event_id
        sim._generation[index] += 1
    if stall == 0:
        _checkpoint_end(sim, job_id, event_id)
    else:
        _push(
            sim,
            sim.now_ms + stall,
            EventKind.CHECKPOINT_END,
            job_id,
            generation=int(sim._generation[index]),
            cause=event_id,
        )


def _periodic_checkpoint_begin(sim: Sim, job_id: int) -> None:
    index = sim._job_index[job_id]
    # A hold that has not started yet does not stop the checkpoint; during an active hold
    # this event is already stale, and the hold's end pushes a due checkpoint again.
    if _state(sim, index) is not JobState.RUNNING or sim._hold_active[index]:
        return
    _accrue(sim, index)
    if int(sim._progress[index]) >= sim._jobs[index].service_ms:
        return
    stall = sim._jobs[index].ckpt_stall_ms
    _change(
        sim,
        index,
        JobState.CHECKPOINTING,
        TransitionReason.PERIODIC_CHECKPOINT_STARTED,
    )
    with _write(
        sim._pending_checkpoint,
        sim._checkpoint_end,
        sim._checkpoint_signal_event,
        sim._generation,
    ):
        sim._pending_checkpoint[index] = sim._progress[index]
        sim._checkpoint_end[index] = sim.now_ms + stall
        sim._checkpoint_signal_event[index] = -1
        sim._generation[index] += 1
    if stall == 0:
        _checkpoint_end(sim, job_id, -1)
    else:
        _push(
            sim,
            sim.now_ms + stall,
            EventKind.CHECKPOINT_END,
            job_id,
            generation=int(sim._generation[index]),
            cause=-1,
        )


def _checkpoint_end(sim: Sim, job_id: int, event_id: int) -> None:
    index = sim._job_index[job_id]
    if _state(sim, index) is not JobState.CHECKPOINTING:
        return
    signal_event = int(sim._checkpoint_signal_event[index])
    with _write(
        sim._saved,
        sim._pending_checkpoint,
        sim._checkpoint_end,
        sim._checkpoint_signal_event,
    ):
        sim._saved[index] = sim._pending_checkpoint[index]
        sim._pending_checkpoint[index] = sim._checkpoint_end[index] = -1
        sim._checkpoint_signal_event[index] = -1
    if signal_event >= 0:
        _close_charge(sim, index)
    plan = sim._plans.get(job_id)
    reuses_plan = plan is not None and (
        signal_event == plan.event_id
        or plan.deadline_ms <= sim.now_ms
        or plan.checkpoint_begin_ms == sim.now_ms
    )
    if reuses_plan and plan is not None:
        _pause_saved(sim, index, plan.event_id)
    else:
        _change(
            sim,
            index,
            JobState.RUNNING,
            TransitionReason.CHECKPOINT_COMMITTED,
            cause=None if event_id < 0 else event_id,
        )
        _schedule_predictions(sim, index)
        # A periodic checkpoint frees no slot, and outside an announced or active cap its
        # lower stall draw cannot admit anything; with no PAUSED job the pass would not
        # call the policy either, so under FIFO it could only repeat the blocked heads'
        # rejections. Under EASY the pass is kept: a reservation moves without any event
        # when a job outlives its estimate, so the pass may backfill a job it passed over.
        if (
            sim.inputs.dispatch == "fifo"
            and sim._announced is None
            and sim._active is None
            and not sim._paused_jobs
        ):
            return
    _request_dispatch(sim)


def _pause_saved(sim: Sim, index: int, event_id: int) -> None:
    allocation, power_before = sim._allocations[index], _power(sim)
    _release(sim, index)
    with _write(
        sim._generation,
        sim._pause_event,
        sim._pause_time,
        sim._checkpoint_signal_event,
    ):
        sim._generation[index] += 1
        sim._pause_event[index] = event_id
        sim._pause_time[index] = sim.now_ms
        sim._checkpoint_signal_event[index] = -1
    _change(
        sim,
        index,
        JobState.PAUSED,
        TransitionReason.PAUSED_AFTER_CHECKPOINT,
        cause=event_id,
        allocation_before=allocation,
        power_before=power_before,
    )
    _drain_empty(sim)
    _open_charge(sim, index, "pause", event_id)
    plan = sim._plans.get(sim._jobs[index].job_id)
    # A job released early by a reused checkpoint keeps its plan, and so cannot resume,
    # until its pause deadline is audited.
    if plan is not None and plan.deadline_ms <= sim.now_ms:
        _drop_plan(sim, index, TransitionReason.PLAN_DEADLINE_AUDITED)
    _request_dispatch(sim)


def _pause_deadline(sim: Sim, job_id: int, event_id: int) -> None:
    index = sim._job_index[job_id]
    state = _state(sim, index)
    if state is JobState.PAUSED:
        if job_id in sim._plans:
            _drop_plan(sim, index, TransitionReason.PLAN_DEADLINE_AUDITED)
            _request_dispatch(sim)
        return
    if state not in _ALLOCATED:
        if job_id in sim._plans:
            _drop_plan(sim, index, TransitionReason.PLAN_DEADLINE_AUDITED)
        return
    _cancel_hold(sim, index)
    reason = (
        TransitionReason.PAUSED_DURING_RESTORE
        if state is JobState.RESTORING
        else TransitionReason.PAUSED_WITH_ROLLBACK
    )
    _accrue(sim, index)
    power_before, progress_before = _power(sim), int(sim._progress[index])
    lost = 0
    _close_charge(sim, index)
    if state is not JobState.RESTORING:
        lost = int(sim._progress[index] - sim._saved[index])
        if lost:
            with _write(sim._progress, sim._rollback):
                sim._progress[index] = sim._saved[index]
                sim._rollback[index] += lost
    allocation = sim._allocations[index]
    _release(sim, index)
    with _write(
        sim._generation,
        sim._pending_checkpoint,
        sim._checkpoint_end,
        sim._checkpoint_signal_event,
        sim._pause_event,
        sim._pause_time,
    ):
        sim._generation[index] += 1
        sim._pending_checkpoint[index] = sim._checkpoint_end[index] = -1
        sim._checkpoint_signal_event[index] = -1
        sim._pause_event[index], sim._pause_time[index] = event_id, sim.now_ms
    _change(
        sim,
        index,
        JobState.PAUSED,
        reason,
        cause=event_id,
        allocation_before=allocation,
        power_before=power_before,
        progress_before=progress_before,
    )
    _drain_empty(sim)
    if lost:
        _rollback_charge(sim, index, event_id, lost)
    _open_charge(sim, index, "pause", event_id)
    if job_id in sim._plans:
        _drop_plan(sim, index, TransitionReason.PLAN_DEADLINE_AUDITED)
    _request_dispatch(sim)


def _restore_end(sim: Sim, job_id: int) -> None:
    index = sim._job_index[job_id]
    if _state(sim, index) is not JobState.RESTORING:
        return
    _close_charge(sim, index)
    with _write(sim._generation):
        sim._generation[index] += 1
    _change(
        sim,
        index,
        JobState.RUNNING,
        TransitionReason.RESTORE_COMPLETED,
        cause=int(sim._pause_event[index]),
    )
    _schedule_predictions(sim, index)
    _request_dispatch(sim)


def _hold_event(sim: Sim, job_id: int, boundary: int) -> None:
    index = sim._job_index[job_id]
    if boundary == 0:
        _start_hold(sim, index)
    else:
        _end_hold(sim, index)


def _start_hold(sim: Sim, index: int) -> None:
    """Start a pending hold, or log a deterministic no-op when the job is not RUNNING with
    work left at its start instant (the Perturbation contract checks it here, not at the
    fork)."""
    if sim._hold_until[index] < 0 or sim._hold_start[index] != sim.now_ms:
        raise RuntimeError("A hold start must match its pending hold")
    job = sim._jobs[index]
    _accrue(sim, index)
    if _state(sim, index) is not JobState.RUNNING or int(sim._progress[index]) >= job.service_ms:
        _clear_hold(sim, index)
        _rejection(sim, index, TransitionReason.INVALID_STATE)
        return
    with _write(sim._hold_active, sim._generation):
        sim._hold_active[index] = 1
        sim._generation[index] += 1
    _invalidate(sim)
    _nonjob(sim, TransitionReason.HOLD_STARTED, index=index)
    _push(
        sim,
        int(sim._hold_until[index]),
        EventKind.HOLD_END,
        job.job_id,
        generation=int(sim._hold_generation[index]),
        cause=1,
    )


def _clear_hold(sim: Sim, index: int) -> None:
    _accrue(sim, index)
    with _write(sim._hold_start, sim._hold_until, sim._hold_active, sim._hold_generation):
        sim._hold_start[index] = -1
        sim._hold_until[index] = -1
        sim._hold_active[index] = 0
        sim._hold_generation[index] += 1
    _invalidate(sim)


def _end_hold(sim: Sim, index: int) -> None:
    if not sim._hold_active[index]:
        return
    _clear_hold(sim, index)
    with _write(sim._generation):
        sim._generation[index] += 1
    _nonjob(sim, TransitionReason.HOLD_ENDED, index=index)
    if _state(sim, index) is JobState.RUNNING:
        _schedule_predictions(sim, index)


def _cancel_hold(sim: Sim, index: int) -> None:
    """End an active hold early. A hold that has not started stays pending, so its own
    start instant decides whether it applies."""
    if not sim._hold_active[index]:
        return
    _clear_hold(sim, index)
    with _write(sim._generation):
        sim._generation[index] += 1
    _nonjob(sim, TransitionReason.HOLD_ENDED, index=index)


def _dispatch(sim: Sim) -> None:
    sim._in_dispatch = True
    try:
        if sim._announced is not None or sim._active is not None or sim._paused_jobs:
            _cut_charges(sim)
            actions, state = sim.policy.on_headroom(_view(sim), sim.policy_state)
            sim.policy_state = state
            sim._completions.clear()
            _invalidate(sim)
            _actions(sim, actions)
        requests, sim._resume_requests = sim._resume_requests, []
        for job_id in requests:
            index = sim._job_index[job_id]
            if _state(sim, index) is not JobState.PAUSED:
                continue
            if job_id in sim._plans:  # released early; its deadline is not yet audited
                sim._resume_requests.append(job_id)
                continue
            allocation = _placement(sim, index)
            if allocation is None and _request_wake(sim, index):
                # A zero-length wake has already completed; otherwise wait for the wake.
                allocation = _placement(sim, index)
                if allocation is None:
                    sim._resume_requests.append(job_id)
                    continue
            if allocation is None:
                reason = (
                    TransitionReason.OVER_POWER
                    if _wake_reservation(sim, index) is not None and _cause(sim) is not None
                    else TransitionReason.NO_RESOURCES
                )
                _rejection(sim, index, reason)
                sim._resume_requests.append(job_id)
            elif not _fits_power(sim, index, allocation):
                _rejection(sim, index, TransitionReason.OVER_POWER)
                sim._resume_requests.append(job_id)
            else:
                _resume(sim, index, allocation)
        for tenant in sim._tenant_order:
            while True:
                index = _waiting_head(sim, tenant)
                if index is None:
                    break
                job = sim._jobs[index]
                allocation = _placement(sim, index)
                if _state(sim, index) is JobState.DEFERRED:
                    if sim._policy_deferred.get(job.job_id, False):
                        _rejection(sim, index, TransitionReason.HELD_BY_POLICY)
                        _backfill_deferred(sim, tenant, index)
                        break
                    if allocation is None:
                        reservation = _wake_reservation(sim, index)
                        if reservation is not None and not _wake_fits(sim, index, reservation):
                            # The wake it needs still fails the guard: stay deferred.
                            _backfill_deferred(sim, tenant, index)
                            break
                        _close_charge(sim, index)
                        sim._policy_deferred.pop(job.job_id, None)
                        _change(
                            sim,
                            index,
                            JobState.QUEUED,
                            TransitionReason.DEFERRAL_RECONSIDERED,
                            cause=_cause(sim),
                        )
                    elif not _fits_power(sim, index, allocation):
                        _backfill_deferred(sim, tenant, index)
                        break
                    else:
                        _close_charge(sim, index)
                        sim._policy_deferred.pop(job.job_id, None)
                        _change(
                            sim,
                            index,
                            JobState.QUEUED,
                            TransitionReason.DEFERRAL_RECONSIDERED,
                            cause=_cause(sim),
                        )
                if allocation is None:
                    if _request_wake(sim, index):
                        if _placement(sim, index) is None:
                            # The head's wake reserves its whole gang, so nothing that
                            # starts now can delay it.
                            _backfill(sim, tenant, index, waking=True)
                            break
                        continue  # a zero-length wake completed: place the head now
                    if _wake_reservation(sim, index) is not None and _cause(sim) is not None:
                        cause = cast(int, _cause(sim))
                        _change(
                            sim,
                            index,
                            JobState.DEFERRED,
                            TransitionReason.CAP_DEFERRED,
                            cause=cause,
                        )
                        sim._policy_deferred[job.job_id] = False
                        _open_charge(sim, index, "defer", cause)
                        _backfill_deferred(sim, tenant, index)
                    else:
                        _rejection(sim, index, TransitionReason.NO_RESOURCES)
                        _backfill(sim, tenant, index, waking=False)
                    break
                if not _fits_power(sim, index, allocation):
                    cause = _cause(sim)
                    if cause is not None:
                        _change(
                            sim,
                            index,
                            JobState.DEFERRED,
                            TransitionReason.CAP_DEFERRED,
                            cause=cause,
                        )
                        sim._policy_deferred[job.job_id] = False
                        _open_charge(sim, index, "defer", cause)
                        _backfill_deferred(sim, tenant, index)
                    else:
                        _rejection(sim, index, TransitionReason.OVER_POWER)
                    break
                _admit(sim, index, allocation)
    finally:
        sim._in_dispatch = False


def _estimate_ms(sim: Sim, index: int) -> int:
    """The scheduler's run-time estimate: the job's own, else the 14-day limit."""
    return scheduler_estimate(sim._jobs[index].scheduler_estimate_ms)


def _estimated_end(sim: Sim, index: int) -> int:
    """When an allocated job is expected to release its slots: after any stall, restore or
    hold in progress, its corrected estimate less the useful work already done."""
    _accrue(sim, index)
    job, state = sim._jobs[index], _state(sim, index)
    begins = sim.now_ms
    if state is JobState.CHECKPOINTING:
        begins = int(sim._checkpoint_end[index])
    elif state is JobState.RESTORING:
        begins = int(sim._state_enter[index]) + job.restore_ms
    elif sim._hold_active[index]:
        begins = int(sim._hold_until[index])
    progress = int(sim._progress[index])
    return (
        max(sim.now_ms, begins) + corrected_estimate(_estimate_ms(sim, index), progress) - progress
    )


def _head_reservation(sim: Sim, head: int) -> tuple[int, frozenset[int]] | None:
    """The blocked head's EASY reservation: its earliest estimated start and the nodes it
    would occupy then, or None when no estimated release lets it fit.

    Slots free now on ON nodes count from now and OFF nodes from now + wake_ms; slots of
    allocated jobs (running, checkpointing, restoring or held) count from their estimated
    ends; WAKING nodes and slots reserved for other jobs never count. At each candidate
    time, in increasing order, the head's gang is placed by the dispatcher's rule on the
    projected free counts; the first time it fits gives the reservation.
    """
    job = sim._jobs[head]
    width = sim._nodes[0].gpu_count
    start = sim.now_ms
    free: dict[int, int] = {}
    releases: list[tuple[int, int, int]] = []
    for node_index, node in enumerate(sim._nodes):
        if node.tenant != job.tenant:
            continue
        state = _nstate(sim, node_index)
        if state is NodeState.WAKING:
            continue
        free[node.node_id] = 0
        if state is NodeState.OFF:
            releases.append((start + sim.inputs.power.wake_ms, node.node_id, node.gpu_count))
            continue
        for slot in range(node.gpu_count):
            if int(sim._node_slots[node_index, slot]) < 0 and int(
                sim._slot_reserved[node_index, slot]
            ) in (-1, job.job_id):
                free[node.node_id] += 1
    for index in sorted(sim._allocated_jobs):
        if sim._jobs[index].tenant != job.tenant:
            continue
        end = _estimated_end(sim, index)
        for node_id, _ in sim._allocations[index]:
            releases.append((end, node_id, 1))
    return earliest_start(free, releases, start, job.gpus, width)


def _deferral_end(sim: Sim) -> int:
    """The latest end of any current deferral: the end of the announced or active event.

    A head is DEFERRED only while an event is announced or active (both the cap check and
    a policy ``Defer`` need one), and that event's CAP_END clears every deferral, a policy
    hold included. Events do not overlap and have one end, so it is also the cap end."""
    event_id = _cause(sim)
    if event_id is None:
        raise RuntimeError("A deferred head outside any event")
    return sim._events[event_id].end_ms


def _deferred_reservation(sim: Sim, head: int) -> DeferredReservation | None:
    """A DEFERRED head's reservation ``(T, N, B)``, or None when no release lets it fit.

    The head's deferral ends at ``E`` (``_deferral_end``) at the latest. There, before the
    head, the dispatcher resumes its tenant's paused jobs, which are never queued behind it;
    so the reservation replays that order on the projected slots (``deferred_start``):

    - allocated jobs release their slots at their estimated ends;
    - each paused job resumes from ``E`` in the engine's order (pause time, then job ID;
      every shipped policy orders a tenant's resumes the same way), on its best-fit gang or,
      failing that, by the wake rule, and holds its slots for its restore time plus its
      estimated remaining work; a paused job that already holds a wake reservation keeps
      those slots, which never count;
    - a job with a pending pause plan releases its slots at the plan's deadline and resumes
      the same way, keeping its progress when a checkpoint is planned and rolling back to
      its last checkpoint otherwise;
    - the head is then placed by the dispatcher's rule, counting OFF nodes that no paused
      job wakes as free from ``E + wake_ms``.

    ``T`` is the first such time at which the head fits, and ``N`` its nodes. ``B`` is the
    time by which a backfilled job on a node of ``N`` must end: ``T``, or ``T - wake_ms``
    when the head would wake a node of ``N``, because a released head wakes OFF nodes only
    once the rest of its gang is free. ``B >= E`` always. A node a paused job takes before
    ``T`` is claimed from that time: a backfilled job there must end by then, so that it
    cannot push the paused job onto another node, possibly one of ``N``.
    """
    job = sim._jobs[head]
    width = sim._nodes[0].gpu_count
    start = max(sim.now_ms, _deferral_end(sim))
    free: dict[int, int] = {}
    own: dict[int, int] = {}
    off: list[int] = []
    for node_index, node in enumerate(sim._nodes):
        if node.tenant != job.tenant:
            continue
        state = _nstate(sim, node_index)
        if state is NodeState.WAKING:
            continue
        if state is NodeState.OFF:
            off.append(node.node_id)
            continue
        free[node.node_id] = own[node.node_id] = 0
        for slot in range(node.gpu_count):
            if int(sim._node_slots[node_index, slot]) >= 0:
                continue
            reserved = int(sim._slot_reserved[node_index, slot])
            if reserved == -1:
                free[node.node_id] += 1
            elif reserved == job.job_id:
                own[node.node_id] += 1
    releases: list[tuple[int, int, int]] = []
    resumes: list[tuple[int, int, int, int]] = []
    for index in sorted(sim._allocated_jobs):
        other = sim._jobs[index]
        if other.tenant != job.tenant:
            continue
        plan = sim._plans.get(other.job_id)
        if plan is None:
            end = _estimated_end(sim, index)
            releases.extend((end, node_id, 1) for node_id, _ in sim._allocations[index])
            continue
        _accrue(sim, index)
        kept = int(
            sim._progress[index] if plan.checkpoint_begin_ms is not None else sim._saved[index]
        )
        run = other.restore_ms + _remaining_ms(sim, index, kept)
        resumes.append((plan.deadline_ms, other.job_id, other.gpus, run))
        releases.extend((plan.deadline_ms, node_id, 1) for node_id, _ in sim._allocations[index])
    for index in sorted(sim._paused_jobs):
        other = sim._jobs[index]
        if other.tenant != job.tenant or other.job_id in sim._wake_jobs:
            continue
        run = other.restore_ms + _remaining_ms(sim, index, int(sim._progress[index]))
        resumes.append((int(sim._pause_time[index]), other.job_id, other.gpus, run))
    resumes.sort()
    return deferred_start(
        free,
        own,
        off,
        releases,
        [(gpus, run) for _, _, gpus, run in resumes],
        start,
        sim.inputs.power.wake_ms,
        job.gpus,
        width,
    )


def _remaining_ms(sim: Sim, index: int, progress_ms: int) -> int:
    """Estimated remaining useful work of a job that has retained ``progress_ms``."""
    return corrected_estimate(_estimate_ms(sim, index), progress_ms) - progress_ms


def _backfill_deferred(sim: Sim, tenant: str, head: int) -> None:
    """Under ``deferred_backfill: "reserved"``, EASY backfill behind a DEFERRED head.

    The head is deferred by the cap (its gang or its wake fails the admission guard) or
    held by a policy ``Defer``. Either way its deferral ends at the latest at the event's
    end ``E`` (``_deferral_end``), where its tenant's paused jobs resume before it. Its
    reservation (``_deferred_reservation``) replays that from ``E``: the first time
    ``T >= E`` at which its gang fits after those resumes, and the nodes ``N`` it would use
    then. Later jobs of the tenant then backfill as behind a resource-blocked head
    (``_backfill``), except that a job on a node of ``N`` must end by ``B``: ``T``, or
    ``T - wake_ms`` when the head would wake a node of ``N``, which it can do only once the
    rest of its gang is free.

    Why this never starts the head later than ``T`` (with accurate estimates): every job on
    a node of ``N``, running or backfilled, is estimated to end by ``B <= T``, the tenant's
    paused jobs are placed ahead of the head as the dispatcher will place them, so ``N`` is
    free at ``T`` and any wake ``N`` needs can begin by ``B``; and ``T >= E``, where no cap
    constrains admissions until the next event's notice, which cannot come before ``E``. A
    backfilled job's power can delay the head only before ``E``, which the reservation never
    promised; that power passes the same admission guard as any admission, so the cap holds
    now. A reconsideration before ``E`` (``deferral_reconsidered``) can start the head
    earlier, never later. The reservation is not protected against a policy that resumes
    paused jobs before ``E`` onto other nodes, or orders a tenant's resumes differently, a
    new event's cap, a node of ``N`` that drains during the cap, or a head whose ON part of
    ``N`` frees after ``E`` (it starts once that part is free plus the wake). An overrun can
    also act through a resume: a job that outlives its estimate on nodes the replay gave a
    paused job sends that job elsewhere at ``E``, possibly onto ``N``, although the resumed
    job itself stays within its estimate. Under the default, ``"blocked"``, the tenant does
    not backfill while its head is DEFERRED.
    """
    if sim.inputs.deferred_backfill == "reserved":
        _backfill(sim, tenant, head, waking=False, deferred=True)


def _backfill(sim: Sim, tenant: str, head: int, *, waking: bool, deferred: bool = False) -> None:
    """EASY backfill behind a head blocked for resources, or, with ``deferred``
    (``_backfill_deferred``), behind a DEFERRED head with its deferred reservation.

    Later queued jobs of the tenant, in FIFO order, start when their gang fits on ON
    nodes now, the admission guard passes, and they do not delay the head: a job on a node
    of the head's reservation must be estimated to end by the reserved start, or by
    ``wake_ms`` earlier when the reservation holds an OFF node, which the head wakes only
    once the rest of its gang is free (``wake_bound``); behind a deferred head, by the limit
    of each node in ``DeferredReservation.limits``. A head
    whose wake is pending holds its whole gang already, so it constrains nothing further;
    a head without any feasible reservation stops backfill. Candidates never request
    wakes, and one that cannot start is passed over without a record.
    """
    if sim.inputs.dispatch != "easy":
        return
    # Free slots on the tenant's ON nodes that no other job reserves: a candidate larger
    # than their total, or than the largest node's share for a one-node gang, cannot fit,
    # so most passes in a busy tenant cost one scan of its nodes.
    width = sim._nodes[0].gpu_count
    free: dict[int, int] = {}
    for node_index, node in enumerate(sim._nodes):
        if node.tenant == tenant and _nstate(sim, node_index) is NodeState.ON:
            free[node_index] = sum(
                1
                for slot in range(node.gpu_count)
                if int(sim._node_slots[node_index, slot]) < 0
                and int(sim._slot_reserved[node_index, slot]) < 0
            )
    # The latest end of a job placed on each limited node (by node ID), once the head's
    # reservation is known; the distinct limits; and, per count of limits a job's end
    # exceeds, the free total and largest node share on the nodes it may still use.
    limits: dict[int, int] | None = {} if waking else None
    thresholds: list[int] = []
    usable: dict[int, tuple[int, int]] = {}
    total, largest = sum(free.values()), max(free.values(), default=0)
    if total == 0:
        return
    # Within a pass, until an admission changes the slots, a queued job's best-fit gang
    # depends only on its GPU count (only a head ever holds its own wake reservation).
    placements: dict[int, Allocation | None] = {}
    queue = sim._tenant_waiting[tenant]
    for index in tuple(queue):
        if index == head or _state(sim, index) is not JobState.QUEUED:
            continue
        gpus = sim._jobs[index].gpus
        if gpus > total or (gpus <= width and gpus > largest):
            continue
        if limits is None:
            if deferred:
                reservation = _deferred_reservation(sim, head)
                if reservation is None:
                    return
                limits = reservation.limits()
            else:
                blocked = _head_reservation(sim, head)
                if blocked is None:
                    return
                start, reserved = blocked
                off = (
                    sim._nodes[node_index].node_id
                    for node_index in range(len(sim._nodes))
                    if sim._nodes[node_index].tenant == tenant
                    and _nstate(sim, node_index) is NodeState.OFF
                )
                bound = wake_bound(start, reserved, off, sim.inputs.power.wake_ms)
                limits = dict.fromkeys(reserved, bound)
            thresholds = sorted(set(limits.values()))
        # A job that would outlast a node's limit must fit off those nodes, so only the
        # free slots of the others can place it; skip it at once when they cannot.
        end = sim.now_ms + _estimate_ms(sim, index)
        cut = bisect.bisect_left(thresholds, end)
        if cut:
            if cut not in usable:
                counts = [
                    count
                    for node_index, count in free.items()
                    if limits.get(sim._nodes[node_index].node_id, end) >= end
                ]
                usable[cut] = (sum(counts), max(counts, default=0))
            spare, widest = usable[cut]
            if gpus > spare or (gpus <= width and gpus > widest):
                continue
        if sim._jobs[index].job_id in sim._wake_jobs:
            allocation = _placement(sim, index)
        else:
            if gpus not in placements:
                placements[gpus] = _placement(sim, index)
            allocation = placements[gpus]
        if allocation is None:
            continue
        if cut and any(limits.get(node_id, end) < end for node_id, _ in allocation):
            continue
        if not _fits_power(sim, index, allocation):
            continue
        _admit(sim, index, allocation)
        placements.clear()
        usable.clear()
        for node_id, _ in allocation:
            free[sim._node_index[node_id]] -= 1
        total, largest = sum(free.values()), max(free.values(), default=0)
        if total == 0:
            return


def _waiting_head(sim: Sim, tenant: str) -> int | None:
    queue = sim._tenant_waiting[tenant]
    while queue and _state(sim, queue[0]) not in (JobState.QUEUED, JobState.DEFERRED):
        queue.pop(0)
    return queue[0] if queue else None


def _actions(sim: Sim, actions: Sequence[Action]) -> None:
    if not isinstance(actions, Sequence):
        raise InvalidActionError("Policy actions must be an ordered sequence")
    seen: set[tuple[type[object], int]] = set()
    resumes: list[int] = []
    for action in actions:
        if not isinstance(action, (Pause, Defer, Resume, CancelPause)):
            raise InvalidActionError("Unknown policy action")
        if type(action.job_id) is not int or action.job_id not in sim._job_index:
            raise InvalidActionError("Policy action names an unknown job")
        index = sim._job_index[action.job_id]
        key = (type(action), action.job_id)
        if key in seen:
            _rejection(sim, index, TransitionReason.DUPLICATE_ACTION)
            continue
        seen.add(key)
        if isinstance(action, Pause):
            _pause_action(sim, index)
        elif isinstance(action, Defer):
            _defer_action(sim, index)
        elif isinstance(action, Resume):
            if _state(sim, index) is JobState.PAUSED:
                resumes.append(action.job_id)
            elif _state(sim, index) is JobState.DEFERRED:
                _close_charge(sim, index)
                sim._policy_deferred.pop(action.job_id, None)
                _change(
                    sim,
                    index,
                    JobState.QUEUED,
                    TransitionReason.DEFERRAL_CLEARED_BY_POLICY,
                    cause=_cause(sim),
                )
            else:
                _rejection(sim, index, TransitionReason.INVALID_STATE)
        else:
            _cancel_action(sim, index)
    if resumes:
        sim._resume_requests = resumes + [
            job_id for job_id in sim._resume_requests if job_id not in resumes
        ]


def _pause_action(sim: Sim, index: int) -> None:
    job, cause = sim._jobs[index], _cause(sim)
    if cause is None:
        _rejection(sim, index, TransitionReason.OUTSIDE_EVENT)
        return
    if job.job_id in sim._plans:
        _rejection(sim, index, TransitionReason.DUPLICATE_ACTION)
        return
    if _state(sim, index) not in _ALLOCATED:
        _rejection(sim, index, TransitionReason.INVALID_STATE)
        return
    deadline = sim.now_ms if sim._active is not None else sim._events[cause].start_ms
    begin = deadline - job.ckpt_stall_ms if deadline - sim.now_ms >= job.ckpt_stall_ms else None
    with _write(sim._plan_generation, sim._pause_deadline):
        sim._plan_generation[index] += 1
        sim._pause_deadline[index] = deadline
    plan = _Plan(job.job_id, cause, deadline, begin, int(sim._plan_generation[index]))
    sim._plans[job.job_id] = plan
    _invalidate(sim)
    _nonjob(sim, TransitionReason.PLAN_CREATED, index=index, cause=cause)
    if begin is not None:
        if begin == sim.now_ms:
            _checkpoint_begin(sim, job.job_id, cause)
        else:
            _push(
                sim,
                begin,
                EventKind.SIGNAL_CHECKPOINT_BEGIN,
                job.job_id,
                generation=plan.generation,
                cause=cause,
            )
    if deadline == sim.now_ms and sim._active is not None:
        _pause_deadline(sim, job.job_id, cause)
        return
    _push(
        sim, deadline, EventKind.PAUSE_DEADLINE, job.job_id, generation=plan.generation, cause=cause
    )


def _defer_action(sim: Sim, index: int) -> None:
    job, cause = sim._jobs[index], _cause(sim)
    if cause is None or _state(sim, index) is not JobState.QUEUED:
        _rejection(
            sim,
            index,
            TransitionReason.OUTSIDE_EVENT if cause is None else TransitionReason.INVALID_STATE,
        )
        return
    head = _waiting_head(sim, job.tenant)
    if head != index or (_placement(sim, index) is None and _wake_reservation(sim, index) is None):
        _rejection(sim, index, TransitionReason.NOT_QUEUE_HEAD)
        return
    _cancel_wake_job(sim, job.job_id)
    _change(sim, index, JobState.DEFERRED, TransitionReason.POLICY_DEFERRED, cause=cause)
    sim._policy_deferred[job.job_id] = True
    _open_charge(sim, index, "defer", cause)


def _cancel_action(sim: Sim, index: int) -> None:
    plan = sim._plans.get(sim._jobs[index].job_id)
    if plan is None:
        _rejection(sim, index, TransitionReason.INVALID_STATE)
    elif plan.checkpoint_begin_ms is not None and sim.now_ms >= plan.checkpoint_begin_ms:
        _rejection(sim, index, TransitionReason.CANCEL_TOO_LATE)
    else:
        _drop_plan(sim, index, TransitionReason.PLAN_CANCELLED_BY_POLICY)


def _drop_plan(sim: Sim, index: int, reason: TransitionReason) -> None:
    job = sim._jobs[index]
    plan = sim._plans.pop(job.job_id)
    _invalidate(sim)
    with _write(sim._plan_generation, sim._pause_deadline):
        sim._plan_generation[index] += 1
        sim._pause_deadline[index] = -1
    _nonjob(sim, reason, index=index, cause=plan.event_id)


def _admit(sim: Sim, index: int, allocation: Allocation) -> None:
    power_before = _power(sim)
    _allocate(sim, index, allocation)
    with _write(sim._first_start, sim._generation):
        if sim._first_start[index] < 0:
            sim._first_start[index] = sim.now_ms
        sim._generation[index] += 1
    _change(
        sim,
        index,
        JobState.RUNNING,
        TransitionReason.ADMITTED,
        allocation_before=(),
        power_before=power_before,
    )
    # The admitted gang need not be the reserved one: release whatever it left reserved.
    _cancel_wake_job(sim, sim._jobs[index].job_id)
    queue = sim._tenant_waiting[sim._jobs[index].tenant]
    if index in queue:
        queue.remove(index)
    _invalidate(sim)
    _schedule_predictions(sim, index)


def _resume(sim: Sim, index: int, allocation: Allocation) -> None:
    event_id = int(sim._pause_event[index])
    _close_charge(sim, index)
    power_before = _power(sim)
    _allocate(sim, index, allocation)
    with _write(sim._generation):
        sim._generation[index] += 1
    _change(
        sim,
        index,
        JobState.RESTORING,
        TransitionReason.RESUMED,
        cause=event_id,
        allocation_before=(),
        power_before=power_before,
    )
    _cancel_wake_job(sim, sim._jobs[index].job_id)
    _open_charge(sim, index, "restore", event_id)
    delay = sim._jobs[index].restore_ms
    if delay == 0:
        _restore_end(sim, sim._jobs[index].job_id)
    else:
        _push(
            sim,
            sim.now_ms + delay,
            EventKind.RESTORE_END,
            sim._jobs[index].job_id,
            generation=int(sim._generation[index]),
            cause=event_id,
        )


def _bump(sim: Sim, node_indices: Sequence[int] | set[int]) -> None:
    """Invalidate the memos of every tenant owning one of these nodes."""
    for tenant in {sim._nodes[node_index].tenant for node_index in node_indices}:
        sim._tenant_version[tenant] += 1


def _placement(sim: Sim, index: int) -> Allocation | None:
    """The job's gang on ON nodes now, memoized until its tenant's nodes change."""
    version = sim._tenant_version[sim._jobs[index].tenant]
    memo = sim._placement_memo.get(index)
    if memo is not None and memo[0] == version:
        return memo[1]
    result = _compute_placement(sim, index)
    sim._placement_memo[index] = (version, result)
    return result


def _compute_placement(sim: Sim, index: int) -> Allocation | None:
    job = sim._jobs[index]
    candidates: list[tuple[int, int, list[int]]] = []
    for node_index, node in enumerate(sim._nodes):
        if node.tenant != job.tenant or _nstate(sim, node_index) is not NodeState.ON:
            continue
        free = [
            slot
            for slot in range(node.gpu_count)
            if int(sim._node_slots[node_index, slot]) == -1
            and int(sim._slot_reserved[node_index, slot]) in (-1, sim._jobs[index].job_id)
        ]
        candidates.append((node.node_id, node_index, free))
    width = sim._nodes[0].gpu_count
    if job.gpus <= width:
        fitting = [entry for entry in candidates if len(entry[2]) >= job.gpus]
        if not fitting:
            return None
        node_id, _, free = min(fitting, key=lambda entry: (len(entry[2]), entry[0]))
        return tuple((node_id, slot) for slot in free[: job.gpus])
    whole, remainder = divmod(job.gpus, width)
    full = sorted(
        (entry for entry in candidates if len(entry[2]) == width), key=lambda entry: entry[0]
    )
    if len(full) < whole:
        return None
    selected: list[tuple[int, int]] = []
    used: set[int] = set()
    for node_id, _, free in full[:whole]:
        used.add(node_id)
        selected.extend((node_id, slot) for slot in free)
    if remainder:
        fitting = [
            entry for entry in candidates if entry[0] not in used and len(entry[2]) >= remainder
        ]
        if not fitting:
            return None
        node_id, _, free = min(fitting, key=lambda entry: (len(entry[2]), entry[0]))
        selected.extend((node_id, slot) for slot in free[:remainder])
    return tuple(sorted(selected))


def _wake_reservation(sim: Sim, index: int) -> Allocation | None:
    """The ON and OFF slots a wake would reserve, memoized like _placement."""
    if not sim.inputs.power.drain_empty_nodes:
        return None
    version = sim._tenant_version[sim._jobs[index].tenant]
    memo = sim._wake_memo.get(index)
    if memo is not None and memo[0] == version:
        return memo[1]
    result = _compute_wake_reservation(sim, index)
    sim._wake_memo[index] = (version, result)
    return result


def _compute_wake_reservation(sim: Sim, index: int) -> Allocation | None:
    job = sim._jobs[index]
    width = sim._nodes[0].gpu_count
    on: list[tuple[int, list[int]]] = []
    off: list[tuple[int, list[int]]] = []
    for node_index, node in enumerate(sim._nodes):
        if node.tenant != job.tenant:
            continue
        state = _nstate(sim, node_index)
        if state not in (NodeState.ON, NodeState.OFF):
            continue
        free = [
            slot
            for slot in range(node.gpu_count)
            if int(sim._node_slots[node_index, slot]) == -1
            and int(sim._slot_reserved[node_index, slot]) in (-1, job.job_id)
        ]
        (on if state is NodeState.ON else off).append((node.node_id, free))
    if job.gpus <= width:
        fitting_on = [entry for entry in on if len(entry[1]) >= job.gpus]
        if fitting_on:
            node_id, free = min(fitting_on, key=lambda entry: (len(entry[1]), entry[0]))
            return tuple((node_id, slot) for slot in free[: job.gpus])
        fitting_off = [entry for entry in off if len(entry[1]) >= job.gpus]
        if not fitting_off:
            return None
        node_id, free = min(fitting_off, key=lambda entry: entry[0])
        return tuple((node_id, slot) for slot in free[: job.gpus])
    whole, remainder = divmod(job.gpus, width)
    full_on = sorted((entry for entry in on if len(entry[1]) == width), key=lambda entry: entry[0])
    full_off = sorted(
        (entry for entry in off if len(entry[1]) == width), key=lambda entry: entry[0]
    )
    full = [*full_on, *full_off]
    if len(full) < whole:
        return None
    chosen = full[:whole]
    used = {node_id for node_id, _ in chosen}
    result = [(node_id, slot) for node_id, free in chosen for slot in free]
    if remainder:
        fitting_on = [entry for entry in on if entry[0] not in used and len(entry[1]) >= remainder]
        fitting_off = [
            entry for entry in off if entry[0] not in used and len(entry[1]) >= remainder
        ]
        candidates = sorted(fitting_on, key=lambda entry: (len(entry[1]), entry[0]))
        if not candidates:
            candidates = sorted(fitting_off, key=lambda entry: entry[0])
        if not candidates:
            return None
        node_id, free = candidates[0]
        result.extend((node_id, slot) for slot in free[:remainder])
    return tuple(sorted(result))


def _request_wake(sim: Sim, index: int) -> bool:
    job = sim._jobs[index]
    if job.job_id in sim._wake_jobs:
        return True
    reservation = _wake_reservation(sim, index)
    if reservation is None:
        return False
    waking = sorted(
        {
            sim._node_index[node_id]
            for node_id, _ in reservation
            if _nstate(sim, sim._node_index[node_id]) is NodeState.OFF
        },
        key=lambda node_index: sim._nodes[node_index].node_id,
    )
    if not waking or not _wake_fits(sim, index, reservation):
        return False
    touched = {sim._node_index[node_id] for node_id, _ in reservation}
    with _write(sim._slot_reserved, sim._wake_reserved_for):
        for node_id, slot in reservation:
            node_index = sim._node_index[node_id]
            sim._slot_reserved[node_index, slot] = job.job_id
            sim._wake_reserved_for[node_index] = job.job_id
    sim._wake_jobs[job.job_id] = reservation
    _bump(sim, touched)
    _refresh_nodes(sim, touched)
    for node_index in waking:
        # One node at a time, so each record carries the draw before and after its wake.
        node, power_before = sim._nodes[node_index], _power(sim)
        with _write(sim._node_state, sim._node_generation):
            sim._node_state[node_index] = _nc(NodeState.WAKING)
            sim._node_generation[node_index] += 1
        _bump(sim, {node_index})
        _refresh_nodes(sim, {node_index})
        _nonjob(sim, TransitionReason.WAKE_STARTED, node_id=node.node_id, power_before=power_before)
        if sim.inputs.power.wake_ms == 0:
            _wake_end(sim, node.node_id)
        else:
            _push(
                sim,
                sim.now_ms + sim.inputs.power.wake_ms,
                EventKind.WAKE_END,
                node.node_id,
                generation=int(sim._node_generation[node_index]),
            )
    return True


def _wake_end(sim: Sim, node_id: int) -> None:
    node_index = sim._node_index[node_id]
    if _nstate(sim, node_index) is not NodeState.WAKING:
        return
    power_before = _power(sim)
    with _write(sim._node_state, sim._node_generation):
        sim._node_state[node_index] = _nc(NodeState.ON)
        sim._node_generation[node_index] += 1
    _bump(sim, {node_index})
    _refresh_nodes(sim, {node_index})
    _nonjob(sim, TransitionReason.WAKE_COMPLETED, node_id=node_id, power_before=power_before)
    _request_dispatch(sim)


def _cancel_wake_job(sim: Sim, job_id: int) -> None:
    reservation = sim._wake_jobs.pop(job_id, None)
    if reservation is None:
        return
    touched = {sim._node_index[node_id] for node_id, _ in reservation}
    with _write(sim._slot_reserved, sim._wake_reserved_for):
        for node_id, slot in reservation:
            node_index = sim._node_index[node_id]
            sim._slot_reserved[node_index, slot] = -1
        for node_index in touched:
            remaining = sorted(int(owner) for owner in sim._slot_reserved[node_index] if owner >= 0)
            sim._wake_reserved_for[node_index] = remaining[0] if remaining else -1
    _bump(sim, touched)
    _refresh_nodes(sim, touched)
    cancelled = sorted(
        (node_index for node_index in touched if _nstate(sim, node_index) is NodeState.WAKING),
        key=lambda node_index: sim._nodes[node_index].node_id,
        reverse=True,
    )
    for node_index in cancelled:
        power_before = _power(sim)
        with _write(sim._node_state, sim._node_generation):
            sim._node_state[node_index] = _nc(NodeState.OFF)
            sim._node_generation[node_index] += 1
        _bump(sim, {node_index})
        _refresh_nodes(sim, {node_index})
        _nonjob(
            sim,
            TransitionReason.WAKE_CANCELLED,
            node_id=sim._nodes[node_index].node_id,
            power_before=power_before,
        )


def _cancel_wakes_for_cap(sim: Sim) -> bool:
    """Cancel unallocated pending wakes, highest node first, while reserved draw exceeds
    the active target; return whether any wake was cancelled."""
    if sim._active is None:
        return False
    target = sim._events[sim._active].target_w
    cancelled = False
    while _power(sim, True) > target:
        waking = sorted(
            (
                (node.node_id, int(sim._wake_reserved_for[index]))
                for index, node in enumerate(sim._nodes)
                if _nstate(sim, index) is NodeState.WAKING and sim._wake_reserved_for[index] >= 0
            ),
            reverse=True,
        )
        if not waking:
            break
        _cancel_wake_job(sim, waking[0][1])
        cancelled = True
    return cancelled


def _drain_empty(sim: Sim) -> None:
    if not sim.inputs.power.drain_empty_nodes or sim._active is None:
        return
    target = sim._events[sim._active].target_w
    while _power(sim, True) > target:
        candidates = [
            index
            for index, node in enumerate(sim._nodes)
            if _nstate(sim, index) is NodeState.ON
            and not np.any(sim._node_slots[index, : node.gpu_count] >= 0)
            and not np.any(sim._slot_reserved[index, : node.gpu_count] >= 0)
        ]
        if not candidates:
            break
        node_index = max(candidates, key=lambda value: sim._nodes[value].node_id)
        node_id = sim._nodes[node_index].node_id
        power_before = _power(sim)
        with _write(sim._node_state, sim._node_generation):
            sim._node_state[node_index] = _nc(NodeState.OFF)
            sim._node_generation[node_index] += 1
        _bump(sim, {node_index})
        _refresh_nodes(sim, {node_index})
        _nonjob(
            sim,
            TransitionReason.NODE_DRAINED,
            node_id=node_id,
            cause=sim._active,
            power_before=power_before,
        )


def _allocate(sim: Sim, index: int, allocation: Allocation) -> None:
    touched: set[int] = set()
    with _write(sim._node_slots, sim._slot_reserved, sim._wake_reserved_for):
        for node_id, slot in allocation:
            node_index = sim._node_index[node_id]
            if sim._node_slots[node_index, slot] != -1:
                raise RuntimeError("Attempted to occupy a used GPU slot")
            sim._node_slots[node_index, slot] = sim._jobs[index].job_id
            sim._slot_reserved[node_index, slot] = -1
            touched.add(node_index)
        for node_index in touched:
            if not np.any(sim._slot_reserved[node_index] >= 0):
                sim._wake_reserved_for[node_index] = -1
    sim._allocations[index] = tuple(sorted(allocation))
    _bump(sim, touched)
    _refresh_nodes(sim, touched)


def _release(sim: Sim, index: int) -> None:
    touched = {sim._node_index[node_id] for node_id, _ in sim._allocations[index]}
    with _write(sim._node_slots):
        for node_id, slot in sim._allocations[index]:
            sim._node_slots[sim._node_index[node_id], slot] = -1
    sim._allocations[index] = ()
    _bump(sim, touched)
    _refresh_nodes(sim, touched)


def _gpu_w(sim: Sim, index: int) -> int:
    job = sim._jobs[index]
    return (sim.inputs.power.gpu_tdp_w * job.active_power_frac_permille + 999) // 1000


def _node_power_raw(sim: Sim, node_index: int, reserved: bool = False) -> int:
    node, model = sim._nodes[node_index], sim.inputs.power
    state = _nstate(sim, node_index)
    if state is NodeState.OFF:
        return 0
    if state is NodeState.WAKING:
        if not reserved:
            return model.waking_node_w
        promised = model.host_w
        for slot in range(node.gpu_count):
            owner = int(sim._slot_reserved[node_index, slot])
            promised += (
                max(_gpu_w(sim, sim._job_index[owner]), model.allocated_idle_w)
                if owner >= 0
                else model.bare_idle_w
            )
        return max(model.waking_node_w, promised)
    result = model.host_w
    for slot in range(node.gpu_count):
        owner = int(sim._node_slots[node_index, slot])
        reserved_owner = int(sim._slot_reserved[node_index, slot])
        if owner < 0 and (not reserved or reserved_owner < 0):
            result += model.bare_idle_w
        else:
            index = sim._job_index[owner if owner >= 0 else reserved_owner]
            if reserved or _state(sim, index) is JobState.RUNNING:
                result += (
                    max(_gpu_w(sim, index), model.allocated_idle_w)
                    if reserved
                    else _gpu_w(sim, index)
                )
            else:
                result += model.allocated_idle_w
    return result


def _refresh_nodes(sim: Sim, node_indices: Sequence[int] | set[int]) -> None:
    indices = tuple(sorted(set(node_indices)))
    if not indices:
        _invalidate(sim)
        return
    with _write(sim._node_actual_w, sim._node_reserved_w):
        for index in indices:
            old_actual = int(sim._node_actual_w[index])
            old_reserved = int(sim._node_reserved_w[index])
            actual = _node_power_raw(sim, index)
            reserved = _node_power_raw(sim, index, True)
            sim._node_actual_w[index] = actual
            sim._node_reserved_w[index] = reserved
            sim._actual_w += actual - old_actual
            sim._reserved_w += reserved - old_reserved
    _invalidate(sim)


def _restate_power(sim: Sim, index: int, was_running: bool, is_running: bool) -> None:
    """Apply a state change's draw change to the job's nodes without recomputing them.

    An occupied slot draws the job's active watts while RUNNING and allocated-idle watts
    otherwise, and reserves the larger of the two in every state, so only the actual draw
    moves, by slots x (draw(new) - draw(old)) on each node of the gang."""
    allocation = sim._allocations[index]
    if allocation and was_running != is_running:
        change = _gpu_w(sim, index) - sim.inputs.power.allocated_idle_w
        if was_running:
            change = -change
        if change:
            # The allocation is sorted, so each node's slots are consecutive.
            with _write(sim._node_actual_w):
                for node_id, _ in allocation:
                    sim._node_actual_w[sim._node_index[node_id]] += change
            sim._actual_w += change * len(allocation)
    _invalidate(sim)


def _node_power(sim: Sim, node_index: int, reserved: bool = False) -> int:
    array = sim._node_reserved_w if reserved else sim._node_actual_w
    return int(array[node_index])


def _power(sim: Sim, reserved: bool = False) -> int:
    return sim._reserved_w if reserved else sim._actual_w


def _cause(sim: Sim) -> int | None:
    return sim._active if sim._active is not None else sim._announced


def _admission_guard(sim: Sim) -> tuple[int, int] | None:
    """(deadline, target) of the announced or active event, or None outside events."""
    event_id = _cause(sim)
    if event_id is None:
        return None
    event = sim._events[event_id]
    return (sim.now_ms if sim._active is not None else event.start_ms), event.target_w


def _projected_admission(sim: Sim, index: int, placement: Allocation, deadline_ms: int) -> int:
    """Reserved draw at ``deadline_ms`` if job ``index`` were admitted on ``placement``.

    Mirrors ``fairdr.policies.common.projected_admission_w`` on the engine's running totals:
    reserved draw less the release of plans due by the deadline, plus the job's increment
    on every placed slot not already reserved for it and the promised draw of every OFF
    node it must wake. Drains are credited only while the event is announced and not yet
    active, in descending node ID while the projection exceeds the target, and never for a
    node of ``placement``; an active cap drains only after releases.
    """
    model, job = sim.inputs.power, sim._jobs[index]
    projected = _power(sim, True)
    due = {plan.job_id for plan in sim._plans.values() if plan.deadline_ms <= deadline_ms}
    for job_id in due:
        held = sim._job_index[job_id]
        per_gpu = max(_gpu_w(sim, held), model.allocated_idle_w)
        projected -= len(sim._allocations[held]) * (per_gpu - model.bare_idle_w)
    increment = max(_gpu_w(sim, index), model.allocated_idle_w) - model.bare_idle_w
    by_node: dict[int, list[int]] = {}
    for node_id, slot in placement:
        by_node.setdefault(sim._node_index[node_id], []).append(slot)
    for node_index, slots in by_node.items():
        if _nstate(sim, node_index) is NodeState.OFF:
            node = sim._nodes[node_index]
            promised = model.host_w + node.gpu_count * model.bare_idle_w + len(slots) * increment
            projected += max(model.waking_node_w, promised)
        else:
            projected += increment * sum(
                int(sim._slot_reserved[node_index, slot]) != job.job_id for slot in slots
            )
    event_id = _cause(sim)
    if sim._active is not None or event_id is None or not model.drain_empty_nodes:
        return projected
    target = sim._events[event_id].target_w
    for node_index in sorted(
        range(len(sim._nodes)), key=lambda value: sim._nodes[value].node_id, reverse=True
    ):
        if projected <= target:
            break
        if node_index in by_node or _nstate(sim, node_index) is not NodeState.ON:
            continue
        node = sim._nodes[node_index]
        owners = {
            int(owner) for owner in sim._node_slots[node_index, : node.gpu_count] if owner >= 0
        }
        if owners.issubset(due) and not np.any(
            sim._slot_reserved[node_index, : node.gpu_count] >= 0
        ):
            projected -= model.host_w + node.gpu_count * model.bare_idle_w
    return projected


def _fits_power(sim: Sim, index: int, placement: Allocation) -> bool:
    """Admission guard for job ``index`` on ``placement`` against the current/announced cap."""
    guard = _admission_guard(sim)
    if guard is None:
        return True
    deadline, target = guard
    return _projected_admission(sim, index, placement, deadline) <= target


def _wake_fits(sim: Sim, index: int, reservation: Allocation) -> bool:
    """A wake must fit both its actual waking draw (under an active cap) and its reservation."""
    guard = _admission_guard(sim)
    if guard is None:
        return True
    _, target = guard
    waking = {
        node_id
        for node_id, _ in reservation
        if _nstate(sim, sim._node_index[node_id]) is NodeState.OFF
    }
    if (
        sim._active is not None
        and _power(sim) + len(waking) * sim.inputs.power.waking_node_w > target
    ):
        return False
    return _fits_power(sim, index, reservation)


def _view(sim: Sim) -> ClusterView:
    if sim._view_cache_version == sim._version and sim._view_cache is not None:
        return sim._view_cache
    _accrue_all(sim)
    jobs: list[JobView] = []
    allocations: list[JobAllocationView] = []
    for index in sorted(sim._live_jobs):
        job, state = sim._jobs[index], _state(sim, index)
        active = _gpu_w(sim, index)
        freeable = (
            (
                job.gpus
                * (max(active, sim.inputs.power.allocated_idle_w) - sim.inputs.power.bare_idle_w)
            )
            if state in _ALLOCATED
            else 0
        )
        jobs.append(
            JobView(
                job.job_id,
                job.tenant,
                job.submit_ms,
                job.gpus,
                state,
                job.gpus * active,
                freeable,
                int(sim._executed[index]),
                max(0, job.predicted_service_ms - int(sim._progress[index])),
                max(0, int(sim._progress[index] - sim._saved[index])),
                job.ckpt_stall_ms,
                job.restore_ms,
                job.priority_tier,
                job.predicted_service_ms,
                int(sim._progress[index]),
                int(sim._state_enter[index]),
                None if sim._checkpoint_end[index] < 0 else int(sim._checkpoint_end[index]),
                None if sim._pause_event[index] < 0 else int(sim._pause_event[index]),
                job.scheduler_estimate_ms,
            )
        )
        allocations.append(JobAllocationView(job.job_id, sim._allocations[index], active))
    nodes = tuple(
        NodeView(
            node.node_id,
            node.tenant,
            _nstate(sim, index),
            tuple(
                None if owner < 0 else int(owner)
                for owner in sim._node_slots[index, : node.gpu_count]
            ),
            tuple(
                None if owner < 0 else int(owner)
                for owner in sim._slot_reserved[index, : node.gpu_count]
            ),
            None if sim._wake_reserved_for[index] < 0 else int(sim._wake_reserved_for[index]),
            sim.inputs.power.host_w,
            sim.inputs.power.bare_idle_w,
            sim.inputs.power.allocated_idle_w,
            sim.inputs.power.waking_node_w,
            _node_power(sim, index),
            _node_power(sim, index, True),
        )
        for index, node in enumerate(sim._nodes)
    )
    plans = tuple(
        PausePlanView(plan.job_id, plan.event_id, plan.deadline_ms, plan.checkpoint_begin_ms)
        for plan in sim._plans.values()
    )
    event_id = _cause(sim)
    result = ClusterView(
        sim.now_ms,
        _power(sim),
        None if sim._active is None else sim._events[sim._active].target_w,
        tuple(jobs),
        sim.inputs.tenants,
        nodes,
        tuple(allocations),
        plans,
        _power(sim, True),
        None if sim._announced is None else sim._events[sim._announced].target_w,
        sim.inputs.power.drain_empty_nodes,
        None if event_id is None else sim._events[event_id],
        tuple(sorted(sim._completions, key=lambda value: (value.completed_ms, value.job_id))),
        tuple(
            TenantUsageView(name, sim._tenant_usage[name])
            for name in sorted(sim._tenant_usage, key=lambda value: value.encode())
        ),
        sim.inputs.resume_ramp_ms,
        sim.inputs.dispatch,
        sim.inputs.power.wake_ms,
        sim.inputs.deferred_backfill,
    )
    sim._view_cache = result
    sim._view_cache_version = sim._version
    return result


def _change(
    sim: Sim,
    index: int,
    new: JobState,
    reason: TransitionReason,
    *,
    cause: int | None = None,
    allocation_before: Allocation | None = None,
    power_before: int | None = None,
    progress_before: int | None = None,
) -> None:
    _accrue(sim, index)
    old = _state(sim, index)
    old_allocation = sim._allocations[index] if allocation_before is None else allocation_before
    old_progress = int(sim._progress[index]) if progress_before is None else progress_before
    old_power = _power(sim) if power_before is None else power_before
    old_code, new_code = int(sim._state[index]), _CODE_BY_STATE[new]
    was, now = _CLASSES[old_code], _CLASSES[new_code]
    with _write(sim._state, sim._state_enter, sim._accrued_until):
        sim._state[index], sim._state_enter[index] = new_code, sim.now_ms
        if now[0] and not was[0]:
            sim._accrued_until[index] = sim.now_ms
    for position, members in enumerate(
        (sim._allocated_jobs, sim._paused_jobs, sim._deferred_jobs, sim._live_jobs)
    ):
        if was[position] != now[position]:
            if now[position]:
                members.add(index)
            else:
                members.discard(index)
    if was[0] != now[0]:
        tenant, gpus = sim._jobs[index].tenant, sim._jobs[index].gpus
        sim._allocated_gpus[tenant] += gpus if now[0] else -gpus
    _restate_power(sim, index, old_code == _RUNNING_CODE, new_code == _RUNNING_CODE)
    _transition(
        sim,
        TransitionKind.JOB_STATE,
        reason,
        index=index,
        cause=cause,
        before=old,
        after=new,
        allocation_before=old_allocation,
        allocation_after=sim._allocations[index],
        power_before=old_power,
        progress_before=old_progress,
    )


def _nonjob(
    sim: Sim,
    reason: TransitionReason,
    *,
    index: int | None = None,
    node_id: int | None = None,
    cause: int | None = None,
    power_before: int | None = None,
) -> None:
    if reason in (
        TransitionReason.EVENT_ANNOUNCED,
        TransitionReason.CAP_STARTED,
        TransitionReason.CAP_ENDED,
    ):
        kind = TransitionKind.CAP
    elif reason in (
        TransitionReason.NODE_DRAINED,
        TransitionReason.WAKE_STARTED,
        TransitionReason.WAKE_COMPLETED,
        TransitionReason.WAKE_CANCELLED,
    ):
        kind = TransitionKind.NODE
    elif reason in (TransitionReason.HOLD_STARTED, TransitionReason.HOLD_ENDED):
        kind = TransitionKind.HOLD
    else:
        kind = TransitionKind.PLAN
    _transition(
        sim,
        kind,
        reason,
        index=index,
        node_id=node_id,
        cause=cause,
        power_before=power_before,
    )


_ADMISSION_REASONS = frozenset(
    (
        TransitionReason.NO_RESOURCES,
        TransitionReason.OVER_POWER,
        TransitionReason.HELD_BY_POLICY,
        TransitionReason.RAMP_NOT_ELIGIBLE,
    )
)


def _rejection(sim: Sim, index: int, reason: TransitionReason) -> None:
    _transition(
        sim,
        TransitionKind.ADMISSION_REJECTED
        if reason in _ADMISSION_REASONS
        else TransitionKind.ACTION_REJECTED,
        reason,
        index=index,
        cause=_cause(sim),
    )


def _transition(
    sim: Sim,
    kind: TransitionKind,
    reason: TransitionReason,
    *,
    index: int | None = None,
    node_id: int | None = None,
    cause: int | None = None,
    before: JobState | None = None,
    after: JobState | None = None,
    allocation_before: Allocation = (),
    allocation_after: Allocation = (),
    power_before: int | None = None,
    progress_before: int | None = None,
) -> None:
    job = None if index is None else sim._jobs[index]
    if index is not None:
        _accrue(sim, index)
    if index is not None and kind is not TransitionKind.JOB_STATE:
        allocation_before = allocation_after = sim._allocations[index]
    actual = _power(sim)
    sim._transitions.append(
        TransitionRecord(
            _record_id(sim),
            sim.now_ms,
            kind,
            sim._event_seq,
            None if job is None else job.job_id,
            None if job is None else job.tenant,
            node_id,
            cause,
            before,
            after,
            reason,
            allocation_before,
            allocation_after,
            actual if power_before is None else power_before,
            actual,
            None if sim._active is None else sim._events[sim._active].target_w,
            progress_before,
            None if index is None else int(sim._progress[index]),
            None if index is None else int(sim._saved[index]),
        )
    )


def _record_id(sim: Sim) -> int:
    value = sim._next_record
    sim._next_record += 1
    return value


def _cut_charges(sim: Sim) -> None:
    slices: list[tuple[int, ChargeKind, int, int, int]] = [
        (job_id, kind, event_id, start, sim.now_ms)
        for job_id, (kind, event_id, start) in sim._open_charges.items()
        if start < sim.now_ms
    ]
    for job_id, kind, event_id, start, end in sorted(
        slices, key=lambda value: (value[3], value[4], value[0], value[1])
    ):
        job = sim._jobs[sim._job_index[job_id]]
        charge = DirectCharge(
            _record_id(sim),
            event_id,
            job_id,
            job.tenant,
            kind,
            start,
            end,
            end - start,
            job.gpus,
            job.gpus * (end - start),
        )
        sim._charges.append(charge)
        sim.policy_state = sim.policy.on_charge(charge, sim.policy_state)
        sim._open_charges[job_id] = (kind, event_id, end)


def _open_charge(sim: Sim, index: int, kind: ChargeKind, event_id: int) -> None:
    _cut_charges(sim)
    job_id = sim._jobs[index].job_id
    if job_id in sim._open_charges:
        raise RuntimeError("A job cannot have overlapping direct-charge categories")
    sim._open_charges[job_id] = (kind, event_id, sim.now_ms)


def _close_charge(sim: Sim, index: int) -> None:
    job_id = sim._jobs[index].job_id
    if job_id in sim._open_charges:
        _cut_charges(sim)
        sim._open_charges.pop(job_id)


def _rollback_charge(sim: Sim, index: int, event_id: int, lost: int) -> None:
    job = sim._jobs[index]
    charge = DirectCharge(
        _record_id(sim),
        event_id,
        job.job_id,
        job.tenant,
        "rollback",
        sim.now_ms,
        sim.now_ms,
        lost,
        job.gpus,
        job.gpus * lost,
    )
    sim._charges.append(charge)
    sim.policy_state = sim.policy.on_charge(charge, sim.policy_state)


def _audit_cap(sim: Sim) -> None:
    if sim._active is None:
        _close_violation(sim)
        return
    event, actual = sim._events[sim._active], _power(sim)
    if actual > event.target_w:
        if sim._violation is None:
            sim._violation = (event.event_id, sim.now_ms, event.target_w, actual, 0)
        else:
            event_id, start, target, peak, energy = sim._violation
            sim._violation = (event_id, start, target, max(peak, actual), energy)
    else:
        _close_violation(sim)


def _close_violation(sim: Sim) -> None:
    if sim._violation is None:
        return
    event_id, start, target, peak, energy = sim._violation
    if sim.now_ms > start:
        sim._violations.append(
            CapViolation(
                _record_id(sim), event_id, start, sim.now_ms, target, peak, peak - target, energy
            )
        )
    sim._violation = None


def records(sim: Sim, *, after_record_id: int | None = None) -> SimRecords:
    """Return records after the shared record cursor without mutating the simulator."""
    if after_record_id is not None and type(after_record_id) is not int:
        raise ValueError("after_record_id must be an integer or None")
    cursor = -1 if after_record_id is None else after_record_id
    return SimRecords(
        tuple(value for value in sim._transitions if value.record_id > cursor),
        tuple(value for value in sim._charges if value.record_id > cursor),
        tuple(value for value in sim._violations if value.record_id > cursor),
    )


def observe_jobs(sim: Sim) -> tuple[JobObservation, ...]:
    """Read per-job state and pending charge slices without changing the run."""
    _accrue_all(sim)
    result = []
    for index, job in enumerate(sim._jobs):
        pending: tuple[DirectCharge, ...] = ()
        opened = sim._open_charges.get(job.job_id)
        if opened is not None and opened[2] < sim.now_ms:
            kind, event_id, start = opened
            duration = sim.now_ms - start
            pending = (
                DirectCharge(
                    -1,
                    event_id,
                    job.job_id,
                    job.tenant,
                    kind,
                    start,
                    sim.now_ms,
                    duration,
                    job.gpus,
                    job.gpus * duration,
                ),
            )
        result.append(
            JobObservation(
                job.job_id,
                job.tenant,
                job.gpus,
                _state(sim, index),
                int(sim._progress[index]),
                int(sim._executed[index]),
                int(sim._rollback[index]),
                None if sim._first_start[index] < 0 else int(sim._first_start[index]),
                None if sim._finish[index] < 0 else int(sim._finish[index]),
                pending,
            )
        )
    return tuple(result)


def _clone(source: Sim) -> Sim:
    clone = copy.copy(source)
    for name, value in source.__dict__.items():
        if isinstance(value, np.ndarray):
            copied = value.copy()
            copied.flags.writeable = False
            setattr(clone, name, copied)
    clone.policy_state = copy.deepcopy(source.policy_state)
    for name in (
        "_allocations",
        "_heap",
        "_resume_requests",
        "_completions",
        "_transitions",
        "_charges",
        "_violations",
    ):
        setattr(clone, name, list(getattr(source, name)))
    for name in (
        "_dispatch_times",
        "_dropped",
        "_noticed",
        "_allocated_jobs",
        "_paused_jobs",
        "_deferred_jobs",
        "_live_jobs",
    ):
        setattr(clone, name, set(getattr(source, name)))
    for name in (
        "_job_index",
        "_node_index",
        "_events",
        "_plans",
        "_policy_deferred",
        "_wake_jobs",
        "_tenant_usage",
        "_allocated_gpus",
        "_tenant_version",
        "_open_charges",
    ):
        setattr(clone, name, dict(getattr(source, name)))
    clone._placement_memo, clone._wake_memo = {}, {}
    clone._tenant_waiting = {
        tenant: list(queue) for tenant, queue in source._tenant_waiting.items()
    }
    clone._view_cache = source._view_cache
    return clone


def snapshot(sim: Sim) -> Snapshot:
    """Copy mutable state without changing the source simulation.

    The source's pending records are folded into its chained log hash first (a memo that
    never changes a digest value), so every branch of the snapshot digests only its own
    records."""
    _fold_log(sim)
    return Snapshot(_clone(sim))


def restore(snap: Snapshot) -> Sim:
    """Restore an independent simulation with no shared mutable storage."""
    if not isinstance(snap, Snapshot):
        raise TypeError("restore requires a Snapshot")
    return _clone(snap._state)


def fork(
    snap: Snapshot, *, drop_event: int | None = None, perturb: Perturbation | None = None
) -> Sim:
    """Restore and optionally remove an event whose notice is still pending."""
    sim = restore(snap)
    if drop_event is not None:
        if type(drop_event) is not int or drop_event not in sim._events:
            raise InvalidForkError("drop_event must name a calendar event")
        event = sim._events[drop_event]
        if drop_event in sim._noticed or sim.now_ms > event.notice_ms:
            raise InvalidForkError("Cannot drop an event after its notice")
        if sim.now_ms == event.notice_ms and not any(
            entry[1] == int(EventKind.NOTICE) and entry[2] == drop_event for entry in sim._heap
        ):
            raise InvalidForkError("The event notice is no longer pending")
        sim._dropped.add(drop_event)
        for job_id, plan in list(sim._plans.items()):
            if plan.event_id == drop_event:
                _drop_plan(
                    sim,
                    sim._job_index[job_id],
                    TransitionReason.PLAN_DROPPED_AT_CAP_END,
                )
    _clean_heap(sim)
    if perturb is not None:
        _apply_perturbation(sim, perturb)
    return sim


def _apply_perturbation(sim: Sim, perturb: Perturbation) -> None:
    if perturb.kind != "execution_hold":
        raise InvalidForkError("Unknown perturbation kind")
    if type(perturb.duration_ms) is not int or perturb.duration_ms <= 0:
        raise InvalidForkError("Hold duration must be a positive integer")
    if not perturb.job_ids or len(set(perturb.job_ids)) != len(perturb.job_ids):
        raise InvalidForkError("Held job IDs must be nonempty and unique")
    offsets = perturb.start_offsets_ms or (0,) * len(perturb.job_ids)
    if len(offsets) != len(perturb.job_ids) or any(
        type(offset) is not int or offset < 0 for offset in offsets
    ):
        raise InvalidForkError("Each held job needs one nonnegative start offset")
    indices: list[int] = []
    tenants: set[str] = set()
    for job_id in perturb.job_ids:
        index = sim._job_index.get(job_id) if type(job_id) is int else None
        if index is None:
            raise InvalidForkError("Every held job must name a job of the run")
        job = sim._jobs[index]
        if job.tenant in tenants:
            raise InvalidForkError("At most one held job per tenant is allowed")
        tenants.add(job.tenant)
        indices.append(index)
    window_end = sim.now_ms + max(offsets) + perturb.duration_ms
    for event in sim._events.values():
        if (
            event.event_id not in sim._dropped
            and event.notice_ms < window_end
            and event.end_ms > sim.now_ms
        ):
            raise InvalidForkError("Execution holds require a cap-free window")
    for index, offset in zip(indices, offsets, strict=True):
        start = sim.now_ms + offset
        with _write(sim._hold_start, sim._hold_until, sim._hold_generation):
            sim._hold_start[index] = start
            sim._hold_until[index] = start + perturb.duration_ms
            sim._hold_generation[index] += 1
        _invalidate(sim)
        # Every hold, including one at the fork instant, starts as an event at priority 13,
        # after same-instant completions, so RUNNING-with-work-left is judged at its start.
        _push(
            sim,
            start,
            EventKind.HOLD_END,
            sim._jobs[index].job_id,
            generation=int(sim._hold_generation[index]),
            cause=0,
        )


_ENCODED_ENUMS: dict[Enum, bytes] = {}
_ENCODED_MEMBERS: dict[int, bytes] = {}
"""The same enum encodings keyed by member identity (members are singletons), which avoids
the Python-level Enum.__hash__ on the record-folding path."""
_LENGTH_TABLE = 4096
_LENGTHS = tuple(size.to_bytes(8, "big") for size in range(_LENGTH_TABLE))
_ADDED_DEFAULTS: dict[type, dict[str, object]] = {
    EngineInputs: {"dispatch": "fifo", "deferred_backfill": "blocked"}
}
"""Fields added after digests were published: encoded only when set, so a FIFO run, and an
EASY run whose deferred heads block backfill, keep their digests."""
_DATACLASS_SHAPES: dict[type, tuple[bytes, tuple[tuple[str, bytes], ...]]] = {}


def _encode(value: object) -> bytes:
    kind = type(value)
    # Exact-type fast paths; subclasses (bool, IntEnum, StrEnum) take the general checks.
    if kind is int:
        data = str(value).encode()
        return b"i" + len(data).to_bytes(8, "big") + data
    if kind is tuple or kind is list:
        parts = [_encode(item) for item in cast(Sequence[object], value)]
        return (
            b"l"
            + len(parts).to_bytes(8, "big")
            + b"".join(len(part).to_bytes(8, "big") + part for part in parts)
        )
    if kind is str:
        data = cast(str, value).encode("utf-8")
        return b"s" + len(data).to_bytes(8, "big") + data
    if value is None:
        return b"n"
    if isinstance(value, bool):
        return b"b1" if value else b"b0"
    if isinstance(value, Enum):
        encoded = _ENCODED_ENUMS.get(value)
        if encoded is None:
            encoded = (
                b"e"
                + _encode(type(value).__module__ + "." + type(value).__qualname__)
                + _encode(value.value)
            )
            _ENCODED_ENUMS[value] = encoded
            _ENCODED_MEMBERS[id(value)] = encoded
        return encoded
    if isinstance(value, int):
        data = str(value).encode()
        return b"i" + len(data).to_bytes(8, "big") + data
    if isinstance(value, Decimal):
        sign, digits, exponent = value.as_tuple()
        return b"q" + _encode((sign, digits, exponent))
    if isinstance(value, str):
        data = value.encode("utf-8")
        return b"s" + len(data).to_bytes(8, "big") + data
    if isinstance(value, bytes):
        return b"y" + len(value).to_bytes(8, "big") + value
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value.astype(value.dtype.newbyteorder("<"), copy=False))
        return b"a" + _encode((array.dtype.str, array.ndim, tuple(array.shape))) + array.tobytes()
    if isinstance(value, BaseModel):
        return (
            b"p"
            + _encode(type(value).__module__ + "." + type(value).__qualname__)
            + _encode(value.model_dump(mode="python"))
        )
    shape = _DATACLASS_SHAPES.get(kind)
    if shape is None and dataclasses.is_dataclass(value) and not isinstance(value, type):
        # The bytes of _encode(tuple((name, field value) pairs)), with each pair's head
        # (list tag, length 2, encoded name) computed once per class.
        heads = []
        for field in dataclasses.fields(value):
            name = _encode(field.name)
            heads.append(
                (field.name, b"l" + (2).to_bytes(8, "big") + len(name).to_bytes(8, "big") + name)
            )
        shape = (b"d" + _encode(kind.__module__ + "." + kind.__qualname__), tuple(heads))
        _DATACLASS_SHAPES[kind] = shape
    if shape is not None:
        pairs = []
        lengths = _LENGTHS
        omitted = _ADDED_DEFAULTS.get(kind)
        for name, head in shape[1]:
            field = getattr(value, name)
            if omitted is not None and name in omitted and field == omitted[name]:
                continue
            field_kind = type(field)
            if field_kind is int:
                data = str(field).encode()
                item = b"i" + lengths[len(data)] + data
            elif field is None:
                item = b"n"
            elif field_kind is tuple or field_kind is str:
                item = _encode_cached(field)
            else:
                item = _ENCODED_MEMBERS.get(id(field)) or _encode(field)
            size = len(item)
            pair = (
                head + (lengths[size] if size < _LENGTH_TABLE else size.to_bytes(8, "big")) + item
            )
            size = len(pair)
            pairs.append(
                (lengths[size] if size < _LENGTH_TABLE else size.to_bytes(8, "big")) + pair
            )
        return shape[0] + b"l" + len(pairs).to_bytes(8, "big") + b"".join(pairs)
    if isinstance(value, (tuple, list)):
        return _encode(list(cast(Sequence[object], value)))
    if isinstance(value, (set, frozenset)):
        return _encode(tuple(sorted(_encode(item) for item in cast(set[object], value))))
    if isinstance(value, dict):
        return b"m" + _encode(
            tuple(
                sorted(
                    (_encode(key), _encode(item))
                    for key, item in cast(dict[object, object], value).items()
                )
            )
        )
    slots = getattr(type(value), "__slots__", ())
    if slots:
        names = (slots,) if isinstance(slots, str) else tuple(slots)
        return (
            b"o"
            + _encode(type(value).__module__ + "." + type(value).__qualname__)
            + _encode(tuple((name, getattr(value, name)) for name in names if hasattr(value, name)))
        )
    raise TypeError(f"Cannot encode {type(value).__qualname__}")


@functools.lru_cache(maxsize=1 << 16)
def _encode_cached(value: object) -> bytes:
    """Encoding of a hashable field value that recurs across records (an allocation tuple,
    a tenant name); the bytes are those of _encode."""
    return _encode(value)


def _fold_log(sim: Sim) -> None:
    """Fold the records appended since the last fold into the chained log hash (R24).

    Each record, in record_id order across transitions, charges and violations, updates
    the chain as ``h = BLAKE2b(h || encode(record))``. Folding is a memo: the hash depends
    only on the record sequence, never on when it is folded."""
    transitions, charges, violations = sim._log_cursor
    pending = sorted(
        (
            *sim._transitions[transitions:],
            *sim._charges[charges:],
            *sim._violations[violations:],
        ),
        key=lambda record: record.record_id,
    )
    if not pending:
        return
    chained = sim._log_hash
    for record in pending:
        chained = hashlib.blake2b(
            chained + _encode(record), digest_size=32, person=b"fairdr-log-v1"
        ).digest()
    sim._log_hash = chained
    sim._log_cursor = (len(sim._transitions), len(sim._charges), len(sim._violations))


def digest(sim: Sim) -> bytes:
    """Return a 32-byte BLAKE2b digest of complete canonical continuation state.

    The log enters through its chained hash, so the cost grows with the records appended
    since the last digest or snapshot, not with the whole history; the immutable inputs and
    bound policy enter through a memoized digest of their own."""
    _fold_log(sim)
    _accrue_all(sim)
    if sim._identity is None:
        sim._identity = hashlib.blake2b(
            _encode((sim.inputs, sim.policy.name, sim.policy, sim._arrivals)),
            digest_size=32,
            person=b"fairdr-inputs-v1",
        ).digest()
    arrays = tuple(
        (name, value)
        for name, value in sorted(sim.__dict__.items())
        if isinstance(value, np.ndarray) and name != "_accrued_until"
    )
    live_heap = tuple(sorted(entry for entry in sim._heap if _live(sim, entry)))
    value = (
        3,
        sim._identity,
        sim.now_ms,
        sim.energy_mj,
        sim.policy_state,
        arrays,
        tuple(sim._allocations),
        live_heap,
        sim._arrival_cursor,
        sim._next_seq,
        sim._announced,
        sim._active,
        sim._dropped,
        sim._noticed,
        sim._plans,
        sim._policy_deferred,
        tuple(sim._resume_requests),
        tuple(sim._completions),
        sim._tenant_usage,
        sim._open_charges,
        sim._next_record,
        sim._violation,
        sim._log_hash,
        sim._actual_w,
        sim._reserved_w,
        sim._wake_jobs,
        sim._tenant_waiting,
    )
    return hashlib.blake2b(_encode(value), digest_size=32, person=b"fairdr-sim-v1").digest()
