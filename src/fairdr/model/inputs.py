"""Input records; engine validation is separate from these immutable declarations."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class JobSpec:
    job_id: int
    tenant: str
    user: str
    submit_ms: int
    service_ms: int
    predicted_service_ms: int
    gpus: int
    nodes: int
    ckpt_interval_ms: int | None
    ckpt_stall_ms: int
    restore_ms: int
    active_power_frac_permille: int
    priority_tier: int


@dataclass(frozen=True, slots=True)
class TenantSpec:
    tenant: str
    quota_gpus: int
    node_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CurtailmentEvent:
    event_id: int
    notice_ms: int
    start_ms: int
    end_ms: int
    target_w: int
