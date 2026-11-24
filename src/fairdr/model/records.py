"""Physical units, states, immutable node views, and event-log records."""

from dataclasses import dataclass
from enum import Enum, IntEnum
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


class EventKind(IntEnum):
    """Heap event kinds; the value is the same-instant priority (lower runs first)."""

    JOB_END = 0
    CHECKPOINT_END = 10
    RESTORE_END = 11
    WAKE_END = 12
    HOLD_END = 13
    CAP_END = 20
    NOTICE = 30
    SIGNAL_CHECKPOINT_BEGIN = 35
    PAUSE_DEADLINE = 40
    CAP_START = 50
    ARRIVAL = 60
    PERIODIC_CHECKPOINT_BEGIN = 70
    DISPATCH = 90


class NodeState(Enum):
    ON = "on"
    OFF = "off"
    WAKING = "waking"


ChargeKind = Literal["pause", "defer", "signal_checkpoint", "restore", "rollback"]


class TransitionKind(Enum):
    """What a transition record describes. The vocabulary is closed; golden data uses the values."""

    JOB_STATE = "job_state"
    PLAN = "plan"
    CAP = "cap"
    NODE = "node"
    HOLD = "hold"
    ADMISSION_REJECTED = "admission_rejected"
    ACTION_REJECTED = "action_rejected"


class TransitionReason(Enum):
    """Why a transition record was written. Each reason belongs to exactly one kind."""

    # Job state changes.
    ARRIVED = "arrived"
    ADMITTED = "admitted"
    CAP_DEFERRED = "cap_deferred"
    POLICY_DEFERRED = "policy_deferred"
    DEFERRAL_RECONSIDERED = "deferral_reconsidered"
    DEFERRAL_CLEARED_BY_POLICY = "deferral_cleared_by_policy"
    DEFERRAL_CLEARED_AT_CAP_END = "deferral_cleared_at_cap_end"
    PERIODIC_CHECKPOINT_STARTED = "periodic_checkpoint_started"
    SIGNAL_CHECKPOINT_STARTED = "signal_checkpoint_started"
    CHECKPOINT_COMMITTED = "checkpoint_committed"
    PAUSED_AFTER_CHECKPOINT = "paused_after_checkpoint"
    PAUSED_WITH_ROLLBACK = "paused_with_rollback"
    PAUSED_DURING_RESTORE = "paused_during_restore"
    RESUMED = "resumed"
    RESTORE_COMPLETED = "restore_completed"
    COMPLETED = "completed"
    # Pause plans.
    PLAN_CREATED = "plan_created"
    PLAN_CANCELLED_BY_POLICY = "plan_cancelled_by_policy"
    PLAN_DROPPED_JOB_DONE = "plan_dropped_job_done"
    PLAN_DROPPED_AT_CAP_END = "plan_dropped_at_cap_end"
    PLAN_DEADLINE_AUDITED = "plan_deadline_audited"
    # Curtailment events.
    EVENT_ANNOUNCED = "event_announced"
    CAP_STARTED = "cap_started"
    CAP_ENDED = "cap_ended"
    # Nodes.
    NODE_DRAINED = "node_drained"
    WAKE_STARTED = "wake_started"
    WAKE_COMPLETED = "wake_completed"
    WAKE_CANCELLED = "wake_cancelled"
    # Diagnostic execution holds.
    HOLD_STARTED = "hold_started"
    HOLD_ENDED = "hold_ended"
    # Admissions and resumes that did not happen at a dispatch pass.
    NO_RESOURCES = "no_resources"
    OVER_POWER = "over_power"
    HELD_BY_POLICY = "held_by_policy"
    RAMP_NOT_ELIGIBLE = "ramp_not_eligible"
    # Policy actions that were not applied.
    DUPLICATE_ACTION = "duplicate_action"
    INVALID_STATE = "invalid_state"
    OUTSIDE_EVENT = "outside_event"
    NOT_QUEUE_HEAD = "not_queue_head"
    CANCEL_TOO_LATE = "cancel_too_late"


_R = TransitionReason
REASON_KIND: dict[TransitionReason, TransitionKind] = {
    **dict.fromkeys(
        (
            _R.ARRIVED,
            _R.ADMITTED,
            _R.CAP_DEFERRED,
            _R.POLICY_DEFERRED,
            _R.DEFERRAL_RECONSIDERED,
            _R.DEFERRAL_CLEARED_BY_POLICY,
            _R.DEFERRAL_CLEARED_AT_CAP_END,
            _R.PERIODIC_CHECKPOINT_STARTED,
            _R.SIGNAL_CHECKPOINT_STARTED,
            _R.CHECKPOINT_COMMITTED,
            _R.PAUSED_AFTER_CHECKPOINT,
            _R.PAUSED_WITH_ROLLBACK,
            _R.PAUSED_DURING_RESTORE,
            _R.RESUMED,
            _R.RESTORE_COMPLETED,
            _R.COMPLETED,
        ),
        TransitionKind.JOB_STATE,
    ),
    **dict.fromkeys(
        (
            _R.PLAN_CREATED,
            _R.PLAN_CANCELLED_BY_POLICY,
            _R.PLAN_DROPPED_JOB_DONE,
            _R.PLAN_DROPPED_AT_CAP_END,
            _R.PLAN_DEADLINE_AUDITED,
        ),
        TransitionKind.PLAN,
    ),
    **dict.fromkeys((_R.EVENT_ANNOUNCED, _R.CAP_STARTED, _R.CAP_ENDED), TransitionKind.CAP),
    **dict.fromkeys(
        (_R.NODE_DRAINED, _R.WAKE_STARTED, _R.WAKE_COMPLETED, _R.WAKE_CANCELLED),
        TransitionKind.NODE,
    ),
    **dict.fromkeys((_R.HOLD_STARTED, _R.HOLD_ENDED), TransitionKind.HOLD),
    **dict.fromkeys(
        (_R.NO_RESOURCES, _R.OVER_POWER, _R.HELD_BY_POLICY, _R.RAMP_NOT_ELIGIBLE),
        TransitionKind.ADMISSION_REJECTED,
    ),
    **dict.fromkeys(
        (
            _R.DUPLICATE_ACTION,
            _R.INVALID_STATE,
            _R.OUTSIDE_EVENT,
            _R.NOT_QUEUE_HEAD,
            _R.CANCEL_TOO_LATE,
        ),
        TransitionKind.ACTION_REJECTED,
    ),
}
"""The kind each reason belongs to."""

_S = JobState
JOB_STATE_CHANGES: dict[TransitionReason, frozenset[tuple[JobState, JobState]]] = {
    _R.ARRIVED: frozenset({(_S.NOT_ARRIVED, _S.QUEUED)}),
    _R.ADMITTED: frozenset({(_S.QUEUED, _S.RUNNING)}),
    _R.CAP_DEFERRED: frozenset({(_S.QUEUED, _S.DEFERRED)}),
    _R.POLICY_DEFERRED: frozenset({(_S.QUEUED, _S.DEFERRED)}),
    _R.DEFERRAL_RECONSIDERED: frozenset({(_S.DEFERRED, _S.QUEUED)}),
    _R.DEFERRAL_CLEARED_BY_POLICY: frozenset({(_S.DEFERRED, _S.QUEUED)}),
    _R.DEFERRAL_CLEARED_AT_CAP_END: frozenset({(_S.DEFERRED, _S.QUEUED)}),
    _R.PERIODIC_CHECKPOINT_STARTED: frozenset({(_S.RUNNING, _S.CHECKPOINTING)}),
    _R.SIGNAL_CHECKPOINT_STARTED: frozenset({(_S.RUNNING, _S.CHECKPOINTING)}),
    _R.CHECKPOINT_COMMITTED: frozenset({(_S.CHECKPOINTING, _S.RUNNING)}),
    _R.PAUSED_AFTER_CHECKPOINT: frozenset({(_S.CHECKPOINTING, _S.PAUSED)}),
    _R.PAUSED_WITH_ROLLBACK: frozenset({(_S.RUNNING, _S.PAUSED), (_S.CHECKPOINTING, _S.PAUSED)}),
    _R.PAUSED_DURING_RESTORE: frozenset({(_S.RESTORING, _S.PAUSED)}),
    _R.RESUMED: frozenset({(_S.PAUSED, _S.RESTORING)}),
    _R.RESTORE_COMPLETED: frozenset({(_S.RESTORING, _S.RUNNING)}),
    _R.COMPLETED: frozenset({(_S.RUNNING, _S.DONE)}),
}
"""Allowed (state_before, state_after) pairs for each job-state reason (simulator.md section 4)."""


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
    """Current slots and known active GPU draw; unallocated live jobs have no slots."""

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
    """Diagnostic execution holds applied at a fork; at most one held job per tenant.

    Held job ``job_ids[i]`` makes no progress over ``[f + start_offsets_ms[i], f +
    start_offsets_ms[i] + duration_ms)``, where ``f`` is the fork instant, and keeps its
    GPUs throughout. An empty ``start_offsets_ms`` starts every hold at the fork. A hold
    applies to a job that is RUNNING with work left at its own start instant, which need
    not be RUNNING at the fork; the engine checks this when the hold starts. A
    single-job placebo is a one-element tuple. Holding one job in each tenant at once is
    valid only inside a cap-free window, where tenants cannot affect each other.

    The record validates its own shape when built: at least one held job, unique integer
    job IDs, a positive integer duration, and either no offsets or one nonnegative integer
    offset per held job. Tenant membership and job state are the engine's to check.
    """

    job_ids: tuple[int, ...]
    duration_ms: TimeMs
    kind: Literal["execution_hold"]
    start_offsets_ms: tuple[TimeMs, ...] = ()

    def __post_init__(self) -> None:
        if self.kind != "execution_hold":
            raise ValueError(f"Unknown perturbation kind {self.kind!r}")
        if not isinstance(self.job_ids, tuple) or not self.job_ids:
            raise ValueError("A perturbation needs a nonempty tuple of held job IDs")
        if any(type(job_id) is not int for job_id in self.job_ids):
            raise ValueError("Held job IDs must be integers")
        if len(set(self.job_ids)) != len(self.job_ids):
            raise ValueError("Held job IDs must be unique")
        if type(self.duration_ms) is not int or self.duration_ms <= 0:
            raise ValueError("A hold must last a positive integer number of milliseconds")
        if not isinstance(self.start_offsets_ms, tuple):
            raise ValueError("Hold start offsets must be a tuple")
        if self.start_offsets_ms and len(self.start_offsets_ms) != len(self.job_ids):
            raise ValueError("Give one start offset per held job, or none")
        if any(type(offset) is not int or offset < 0 for offset in self.start_offsets_ms):
            raise ValueError("Hold start offsets must be nonnegative integers")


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
    """One logged change. Job-state records carry an allowed state pair; others carry none."""

    record_id: int
    time_ms: TimeMs
    kind: TransitionKind
    event_seq: int
    job_id: int | None
    tenant: str | None
    node_id: int | None
    cause_event_id: int | None
    state_before: JobState | None
    state_after: JobState | None
    reason: TransitionReason
    allocation_before: Allocation
    allocation_after: Allocation
    power_before_w: PowerW
    power_after_w: PowerW
    cap_w: PowerW | None
    progress_before_ms: TimeMs | None
    progress_after_ms: TimeMs | None
    saved_progress_ms: TimeMs | None

    def __post_init__(self) -> None:
        if REASON_KIND[self.reason] is not self.kind:
            raise ValueError(
                f"Reason {self.reason.value} does not belong to kind {self.kind.value}"
            )
        states = (self.state_before, self.state_after)
        if self.kind is TransitionKind.JOB_STATE:
            if states not in JOB_STATE_CHANGES[self.reason]:
                raise ValueError(f"State change {states} is not allowed for {self.reason.value}")
        elif states != (None, None):
            raise ValueError("Only job-state records carry job states")


@dataclass(frozen=True, slots=True)
class CapViolation:
    """Interval [start_ms, end_ms) with end_ms > start_ms during which draw exceeded the target.

    The cap is audited once per timestamp, after that timestamp's dispatch pass, so a
    transient excess that is resolved at the same instant is never recorded.
    """

    record_id: int
    cause_event_id: int
    start_ms: TimeMs
    end_ms: TimeMs
    target_w: PowerW
    max_actual_w: PowerW
    max_excess_w: PowerW
    excess_mj: EnergyMj


@dataclass(frozen=True, slots=True)
class SimRecords:
    """Append-only engine output, each tuple ordered by record_id."""

    transitions: tuple[TransitionRecord, ...]
    charges: tuple[DirectCharge, ...]
    violations: tuple[CapViolation, ...]


@dataclass(frozen=True, slots=True)
class JobObservation:
    """Offline per-job state read at a run_until boundary; never passed to a policy."""

    job_id: int
    tenant: str
    gpus: int
    state: JobState
    progress_ms: TimeMs
    executed_ms: TimeMs
    rollback_ms: TimeMs
    first_start_ms: TimeMs | None
    finish_ms: TimeMs | None
    pending_charges: tuple[DirectCharge, ...]
