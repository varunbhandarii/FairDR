"""Small hand-authored policy cases, independent of a simulator implementation."""

from dataclasses import replace

from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import JobAllocationView, JobState, NodeState, NodeView
from fairdr.policies.api import ClusterView, JobView

MINUTE = 60_000


def job(job_id: int, tenant: str, gpus: int, service_min: int, **overrides: object) -> JobView:
    value = JobView(
        job_id=job_id,
        tenant=tenant,
        submit_ms=0,
        gpus=gpus,
        state=JobState.RUNNING,
        power_w=gpus * 240,
        freeable_w=gpus * 210,
        elapsed_ms=0,
        est_remaining_ms=service_min * MINUTE,
        since_ckpt_ms=0,
        ckpt_stall_ms=0,
        restore_ms=0,
        priority_tier=0,
        predicted_service_ms=service_min * MINUTE,
        progress_ms=0,
        state_enter_ms=0,
        checkpoint_end_ms=None,
        pause_cause_event_id=None,
    )
    return replace(value, **overrides)  # type: ignore[arg-type]


def view(
    jobs: tuple[JobView, ...],
    tenants: tuple[TenantSpec, ...],
    event: CurtailmentEvent,
    *,
    now_ms: int | None = None,
) -> ClusterView:
    slots: dict[int, list[int | None]] = {
        node: [None] * 8 for tenant in tenants for node in tenant.node_ids
    }
    allocations = []
    for entry in jobs:
        allocation = []
        if entry.state in (JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING):
            tenant = next(tenant for tenant in tenants if tenant.tenant == entry.tenant)
            available = [
                (node, slot)
                for node in tenant.node_ids
                for slot in range(8)
                if slots[node][slot] is None
            ]
            if len(available) < entry.gpus:
                raise ValueError("Test case oversubscribes its tenant")
            for node, slot in available[: entry.gpus]:
                slots[node][slot] = entry.job_id
                allocation.append((node, slot))
        allocations.append(JobAllocationView(entry.job_id, tuple(allocation), 240))
    by_id = {entry.job_id: entry for entry in jobs}
    nodes = []
    for tenant in tenants:
        for node_id in tenant.node_ids:
            reserved = sum(30 if owner is None else 240 for owner in slots[node_id])
            actual = sum(
                30
                if owner is None
                or by_id[owner].state in (JobState.CHECKPOINTING, JobState.RESTORING)
                else 240
                for owner in slots[node_id]
            )
            nodes.append(
                NodeView(
                    node_id,
                    tenant.tenant,
                    NodeState.ON,
                    tuple(slots[node_id]),
                    (None,) * 8,
                    None,
                    0,
                    30,
                    30,
                    0,
                    actual,
                    reserved,
                )
            )
    now = event.notice_ms if now_ms is None else now_ms
    return ClusterView(
        now_ms=now,
        power_w=sum(node.actual_power_w for node in nodes),
        cap_w=event.target_w if event.start_ms <= now < event.end_ms else None,
        jobs=jobs,
        tenants=tenants,
        nodes=tuple(nodes),
        allocations=tuple(allocations),
        pause_plans=(),
        reserved_power_w=sum(node.reserved_power_w for node in nodes),
        announced_target_w=event.target_w if now < event.start_ms else None,
        drain_empty_nodes=False,
        active_event=event,
        new_completions=(),
        tenant_usage=(),
        resume_ramp_ms=0,
    )


def toy1() -> ClusterView:
    jobs = tuple(
        job(i, tenant, gpus, service, ckpt_stall_ms=MINUTE, restore_ms=2 * MINUTE)
        for i, tenant, gpus, service in ((1, "A", 4, 120), (2, "A", 4, 60), (3, "B", 8, 180))
    )
    jobs += (job(4, "B", 8, 30, state=JobState.QUEUED, power_w=0, freeable_w=0),)
    return view(
        jobs,
        (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,))),
        CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 2688),
    )


def toy2() -> ClusterView:
    return view(
        (job(1, "A", 16, 600), job(2, "B", 8, 1000)),
        (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 8, (2,))),
        CurtailmentEvent(1, 50 * MINUTE, 60 * MINUTE, 120 * MINUTE, 4080),
    )
