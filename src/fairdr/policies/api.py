"""Policy-visible data excludes true service and future event predictions."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import (
    DirectCharge,
    JobAllocationView,
    JobState,
    NodeView,
    PausePlanView,
)


@dataclass(frozen=True, slots=True)
class JobView:
    """One live job (QUEUED through RESTORING); DONE and NOT_ARRIVED jobs are omitted.

    ``pause_cause_event_id`` is set for every PAUSED job. ``submit_ms`` with ``job_id``
    gives the tenant's FIFO order. True service and future completions are never visible.
    """

    job_id: int
    tenant: str
    submit_ms: int
    gpus: int
    state: JobState
    power_w: int
    freeable_w: int
    elapsed_ms: int
    est_remaining_ms: int
    since_ckpt_ms: int
    ckpt_stall_ms: int
    restore_ms: int
    priority_tier: int
    predicted_service_ms: int
    progress_ms: int
    state_enter_ms: int
    checkpoint_end_ms: int | None
    pause_cause_event_id: int | None
    scheduler_estimate_ms: int | None = None


@dataclass(frozen=True, slots=True)
class CompletionObservation:
    """Completed useful execution only; excludes queue, checkpoint, pause, restore."""

    job_id: int
    tenant: str
    completed_ms: int
    predicted_service_ms: int
    observed_service_ms: int


@dataclass(frozen=True, slots=True)
class TenantUsageView:
    """Cumulative allocated GPU-ms, including checkpoint, restore and rolled-back work."""

    tenant: str
    attained_gpu_ms: int


@dataclass(frozen=True, slots=True)
class ClusterView:
    """Policy-visible state at one callback. ``new_completions`` holds only the completions
    since the previous callback, ordered by (completed_ms, job_id).

    ``allocations`` supplies active-power metadata for every live job, including an
    empty allocation for an unallocated job. Queue-aware scoring needs the queued
    head's active GPU draw without revealing its true runtime. ``pause_plans`` retains
    accepted selection order, so reversing it gives a deterministic pruning order.
    """

    now_ms: int
    power_w: int
    cap_w: int | None
    jobs: tuple[JobView, ...]
    tenants: tuple[TenantSpec, ...]
    nodes: tuple[NodeView, ...]
    allocations: tuple[JobAllocationView, ...]
    pause_plans: tuple[PausePlanView, ...]
    reserved_power_w: int
    announced_target_w: int | None
    drain_empty_nodes: bool
    active_event: CurtailmentEvent | None
    new_completions: tuple[CompletionObservation, ...]
    tenant_usage: tuple[TenantUsageView, ...]
    resume_ramp_ms: int
    dispatch: Literal["fifo", "easy"] = "fifo"
    wake_ms: int = 0
    deferred_backfill: Literal["blocked", "reserved"] = "blocked"


@dataclass(frozen=True, slots=True)
class Pause:
    job_id: int


@dataclass(frozen=True, slots=True)
class Defer:
    job_id: int


@dataclass(frozen=True, slots=True)
class Resume:
    job_id: int


@dataclass(frozen=True, slots=True)
class CancelPause:
    """Withdraw a pending pause plan before its signal checkpoint begins, or before its
    deadline if no checkpoint is planned. Each policy decides which plans to withdraw."""

    job_id: int


type Action = Pause | Defer | Resume | CancelPause


class CurtailmentPolicy[State](Protocol):
    @property
    def name(self) -> str: ...

    def init_state(self, tenants: Sequence[TenantSpec]) -> State: ...

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: State
    ) -> tuple[list[Action], State]: ...

    def on_headroom(self, view: ClusterView, state: State) -> tuple[list[Action], State]: ...

    def on_charge(self, charge: DirectCharge, state: State) -> State: ...
