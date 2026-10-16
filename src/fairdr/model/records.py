"""Physical units, states, immutable node views, and event-log records."""

from dataclasses import dataclass
from enum import Enum
from typing import Literal

TimeMs = int
PowerW = int
EnergyMj = int
GpuMs = int
EventKey = tuple[TimeMs, int, int, int]
Allocation = tuple[tuple[int, int], ...]


class JobState(Enum):
    NOT_ARRIVED = "not_arrived"
    QUEUED = "queued"
    RUNNING = "running"
    CHECKPOINTING = "checkpointing"
    PAUSED = "paused"
    RESTORING = "restoring"
    DEFERRED = "deferred"
    DONE = "done"


class NodeState(Enum):
    ON = "on"
    OFF = "off"
    WAKING = "waking"


ChargeKind = Literal["pause", "defer", "signal_checkpoint", "restore", "rollback"]


@dataclass(frozen=True, slots=True)
class NodeSpec:
    node_id: int
    tenant: str
    gpu_count: int


@dataclass(frozen=True, slots=True)
class PowerModelSpec:
    gpu_tdp_w: PowerW
    bare_idle_w: PowerW
    allocated_idle_w: PowerW
    host_w: PowerW
    waking_node_w: PowerW
    wake_ms: TimeMs
    drain_empty_nodes: bool


@dataclass(frozen=True, slots=True)
class NodeView:
    node_id: int
    tenant: str
    state: NodeState
    slot_job_ids: tuple[int | None, ...]
    slot_reserved_for: tuple[int | None, ...]
    wake_reserved_for: int | None
    host_w: PowerW
    bare_idle_w: PowerW
    allocated_idle_w: PowerW
    waking_node_w: PowerW
    actual_power_w: PowerW
    reserved_power_w: PowerW


@dataclass(frozen=True, slots=True)
class JobAllocationView:
    job_id: int
    allocation: Allocation
    active_gpu_w: PowerW


@dataclass(frozen=True, slots=True)
class PausePlanView:
    job_id: int
    cause_event_id: int
    deadline_ms: TimeMs
    checkpoint_begin_ms: TimeMs | None


@dataclass(frozen=True, slots=True)
class Perturbation:
    job_id: int
    duration_ms: TimeMs
    kind: Literal["execution_hold"]


@dataclass(frozen=True, slots=True)
class DirectCharge:
    record_id: int
    cause_event_id: int
    job_id: int
    tenant: str
    kind: ChargeKind
    interval_start_ms: TimeMs
    interval_end_ms: TimeMs
    duration_ms: TimeMs  # Lost service for rollback; elapsed duration otherwise.
    gpus: int
    gpu_ms: GpuMs


@dataclass(frozen=True, slots=True)
class TransitionRecord:
    record_id: int
    time_ms: TimeMs
    kind: str
    event_seq: int
    job_id: int | None
    tenant: str | None
    node_id: int | None
    cause_event_id: int | None
    state_before: JobState | None
    state_after: JobState | None
    reason: str
    allocation_before: Allocation
    allocation_after: Allocation
    power_before_w: PowerW
    power_after_w: PowerW
    cap_w: PowerW | None
    progress_before_ms: TimeMs | None
    progress_after_ms: TimeMs | None
    saved_progress_ms: TimeMs | None


@dataclass(frozen=True, slots=True)
class CapViolation:
    record_id: int
    time_ms: TimeMs
    cause_event_id: int
    target_w: PowerW
    actual_w: PowerW
    excess_w: PowerW
