"""Policy-visible data excludes true service and future event predictions."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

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
    job_id: int
    tenant: str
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


@dataclass(frozen=True, slots=True)
class CompletionObservation:
    """Completed useful execution only; excludes queue, checkpoint, pause, restore."""

    job_id: int
    tenant: str
    completed_ms: int
    predicted_service_ms: int
    observed_service_ms: int


@dataclass(frozen=True, slots=True)
class ClusterView:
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
    completions: tuple[CompletionObservation, ...]
    resume_ramp_ms: int


@dataclass(frozen=True, slots=True)
class Pause:
    job_id: int


@dataclass(frozen=True, slots=True)
class Defer:
    job_id: int


@dataclass(frozen=True, slots=True)
class Resume:
    job_id: int


type Action = Pause | Defer | Resume


class CurtailmentPolicy[State](Protocol):
    @property
    def name(self) -> str: ...

    def init_state(self, tenants: Sequence[TenantSpec]) -> State: ...

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: State
    ) -> tuple[list[Action], State]: ...

    def on_headroom(self, view: ClusterView, state: State) -> tuple[list[Action], State]: ...

    def on_charge(self, charge: DirectCharge, state: State) -> State: ...
