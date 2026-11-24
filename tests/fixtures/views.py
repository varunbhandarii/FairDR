"""Consistent policy views built without a simulator, so policy tests never wait for one.

Derived fields follow the engine's view. An empty slot draws bare idle; an occupied slot
draws its job's active watts while RUNNING and allocated idle while CHECKPOINTING or
RESTORING, and reserves max(active, allocated idle) in every allocated state. Every live
job has one JobAllocationView, with no slots unless it is allocated. Placement is best
fit: a gang of up to one node goes on the fullest node that fits it, a larger gang on
whole free nodes plus a best-fit remainder.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

from hypothesis import strategies as st

from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import (
    Allocation,
    JobAllocationView,
    JobState,
    NodeState,
    NodeView,
    PausePlanView,
    PowerModelSpec,
)
from fairdr.policies.api import ClusterView, CompletionObservation, JobView, TenantUsageView

GPUS_PER_NODE = 8
POWER = PowerModelSpec(
    gpu_tdp_w=300,
    bare_idle_w=30,
    allocated_idle_w=60,
    host_w=560,
    waking_node_w=800,
    wake_ms=300_000,
    drain_empty_nodes=False,
)
ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))
LIVE = ALLOCATED | {JobState.QUEUED, JobState.DEFERRED, JobState.PAUSED}
TENANT_NAMES = ("A", "B", "C", "Z9", "a", "b", "vcJsw", "vcKeu")
"""Mixed case, so UTF-8 byte order differs from case-insensitive order."""

type EventStatus = Literal["none", "notice", "active"]
"""Whether a view has no event, an announced one, or an active one."""


def active_gpu_w(permille: int, power: PowerModelSpec = POWER) -> int:
    """Per-GPU active draw, rounded up as the engine rounds it."""
    return (power.gpu_tdp_w * permille + 999) // 1000


def tenants(*node_counts: tuple[str, int]) -> tuple[TenantSpec, ...]:
    """Whole-node tenants in UTF-8 order, nodes numbered consecutively in that order."""
    ordered = sorted(node_counts, key=lambda entry: entry[0].encode("utf-8"))
    if not ordered or len({name for name, _ in ordered}) != len(ordered):
        raise ValueError("Tenant names must be nonempty and unique")
    result: list[TenantSpec] = []
    first = 0
    for name, count in ordered:
        if count < 1:
            raise ValueError("Every tenant needs at least one node")
        result.append(TenantSpec(name, count * GPUS_PER_NODE, tuple(range(first, first + count))))
        first += count
    return tuple(result)


@dataclass(frozen=True, slots=True)
class JobDraft:
    """The policy-visible facts a test chooses; cluster_view derives the rest.

    ``allocation`` of None places an allocated job automatically. A CHECKPOINTING job's
    ``checkpoint_end_ms`` defaults to ``now_ms + ckpt_stall_ms`` and a PAUSED job's
    ``pause_cause_event_id`` to the view's event, or 0 without one.
    """

    job_id: int
    tenant: str
    gpus: int = 1
    state: JobState = JobState.RUNNING
    active_gpu_w: int = 240
    submit_ms: int = 0
    state_enter_ms: int = 0
    predicted_service_ms: int = 3_600_000
    progress_ms: int = 0
    rollback_ms: int = 0
    saved_progress_ms: int = 0
    ckpt_stall_ms: int = 3_600
    restore_ms: int = 40_000
    priority_tier: int = 0
    checkpoint_end_ms: int | None = None
    pause_cause_event_id: int | None = None
    allocation: Allocation | None = None


def pause_plan(
    job_id: int, event: CurtailmentEvent, *, checkpoint_begin_ms: int | None = None
) -> PausePlanView:
    """A notice-time plan: deadline at the event start."""
    return PausePlanView(job_id, event.event_id, event.start_ms, checkpoint_begin_ms)


def place(tenant: TenantSpec, slots: dict[int, list[int | None]], gpus: int) -> Allocation | None:
    """Best-fit placement on the tenant's free slots, or None when the gang does not fit."""
    free = {
        node: [s for s, owner in enumerate(slots[node]) if owner is None]
        for node in tenant.node_ids
    }
    if gpus <= GPUS_PER_NODE:
        fitting = [node for node in tenant.node_ids if len(free[node]) >= gpus]
        if not fitting:
            return None
        node = min(fitting, key=lambda entry: (len(free[entry]), entry))
        return tuple((node, slot) for slot in free[node][:gpus])
    whole, remainder = divmod(gpus, GPUS_PER_NODE)
    empty = [node for node in tenant.node_ids if len(free[node]) == GPUS_PER_NODE]
    if len(empty) < whole:
        return None
    chosen = [(node, slot) for node in empty[:whole] for slot in free[node]]
    if remainder:
        rest = [
            node
            for node in tenant.node_ids
            if node not in empty[:whole] and len(free[node]) >= remainder
        ]
        if not rest:
            return None
        node = min(rest, key=lambda entry: (len(free[entry]), entry))
        chosen.extend((node, slot) for slot in free[node][:remainder])
    return tuple(sorted(chosen))


def cluster_view(
    tenant_specs: Sequence[TenantSpec],
    drafts: Sequence[JobDraft],
    *,
    now_ms: int = 0,
    event: CurtailmentEvent | None = None,
    plans: Sequence[PausePlanView] = (),
    new_completions: Sequence[CompletionObservation] = (),
    tenant_usage: Sequence[TenantUsageView] | None = None,
    power: PowerModelSpec = POWER,
) -> ClusterView:
    """Build a view whose jobs, slots, power and plans agree; raise ValueError otherwise."""
    by_tenant = {spec.tenant: spec for spec in tenant_specs}
    slots: dict[int, list[int | None]] = {
        node: [None] * GPUS_PER_NODE for spec in tenant_specs for node in spec.node_ids
    }
    ordered = sorted(drafts, key=lambda draft: draft.job_id)
    if len({draft.job_id for draft in ordered}) != len(ordered):
        raise ValueError("Job IDs must be unique")
    jobs: list[JobView] = []
    allocations: list[JobAllocationView] = []
    for draft in ordered:
        spec = by_tenant.get(draft.tenant)
        if spec is None:
            raise ValueError(f"Job {draft.job_id} names an unknown tenant")
        allocation: Allocation = ()
        if draft.state in ALLOCATED:
            placed = (
                place(spec, slots, draft.gpus) if draft.allocation is None else draft.allocation
            )
            if placed is None:
                raise ValueError(f"Job {draft.job_id} does not fit its tenant's free slots")
            for node, slot in placed:
                if node not in spec.node_ids or slots[node][slot] is not None:
                    raise ValueError(f"Job {draft.job_id} cannot occupy node {node} slot {slot}")
                slots[node][slot] = draft.job_id
            allocation = tuple(sorted(placed))
        elif draft.allocation:
            raise ValueError(f"Job {draft.job_id} holds slots outside an allocated state")
        checkpoint_end = draft.checkpoint_end_ms
        if draft.state is JobState.CHECKPOINTING and checkpoint_end is None:
            checkpoint_end = now_ms + draft.ckpt_stall_ms
        cause = draft.pause_cause_event_id
        if draft.state is JobState.PAUSED and cause is None:
            cause = 0 if event is None else event.event_id
        jobs.append(
            JobView(
                job_id=draft.job_id,
                tenant=draft.tenant,
                submit_ms=draft.submit_ms,
                gpus=draft.gpus,
                state=draft.state,
                power_w=draft.gpus * draft.active_gpu_w,
                freeable_w=(
                    draft.gpus
                    * (max(draft.active_gpu_w, power.allocated_idle_w) - power.bare_idle_w)
                    if draft.state in ALLOCATED
                    else 0
                ),
                elapsed_ms=draft.progress_ms + draft.rollback_ms,
                est_remaining_ms=max(0, draft.predicted_service_ms - draft.progress_ms),
                since_ckpt_ms=draft.progress_ms - draft.saved_progress_ms,
                ckpt_stall_ms=draft.ckpt_stall_ms,
                restore_ms=draft.restore_ms,
                priority_tier=draft.priority_tier,
                predicted_service_ms=draft.predicted_service_ms,
                progress_ms=draft.progress_ms,
                state_enter_ms=draft.state_enter_ms,
                checkpoint_end_ms=checkpoint_end,
                pause_cause_event_id=cause,
            )
        )
        allocations.append(JobAllocationView(draft.job_id, allocation, draft.active_gpu_w))
    states = {job.job_id: job.state for job in jobs}
    active = {entry.job_id: entry.active_gpu_w for entry in allocations}
    bare, idle = power.bare_idle_w, power.allocated_idle_w
    nodes = tuple(
        NodeView(
            node_id=node,
            tenant=spec.tenant,
            state=NodeState.ON,
            slot_job_ids=tuple(slots[node]),
            slot_reserved_for=(None,) * GPUS_PER_NODE,
            wake_reserved_for=None,
            host_w=power.host_w,
            bare_idle_w=power.bare_idle_w,
            allocated_idle_w=power.allocated_idle_w,
            waking_node_w=power.waking_node_w,
            actual_power_w=power.host_w
            + sum(_slot_actual_w(owner, states, active, bare, idle) for owner in slots[node]),
            reserved_power_w=power.host_w
            + sum(_slot_reserved_w(owner, active, bare, idle) for owner in slots[node]),
        )
        for spec in sorted(tenant_specs, key=lambda entry: entry.tenant.encode("utf-8"))
        for node in spec.node_ids
    )
    usage = (
        tuple(TenantUsageView(spec.tenant, 0) for spec in tenant_specs)
        if tenant_usage is None
        else tuple(tenant_usage)
    )
    announced = event is not None and now_ms < event.start_ms
    view = ClusterView(
        now_ms=now_ms,
        power_w=sum(node.actual_power_w for node in nodes),
        cap_w=None if event is None or announced else event.target_w,
        jobs=tuple(jobs),
        tenants=tuple(sorted(tenant_specs, key=lambda entry: entry.tenant.encode("utf-8"))),
        nodes=tuple(sorted(nodes, key=lambda node: node.node_id)),
        allocations=tuple(allocations),
        pause_plans=tuple(plans),
        reserved_power_w=sum(node.reserved_power_w for node in nodes),
        announced_target_w=event.target_w if event is not None and announced else None,
        drain_empty_nodes=False,
        active_event=event,
        new_completions=tuple(new_completions),
        tenant_usage=tuple(sorted(usage, key=lambda entry: entry.tenant.encode("utf-8"))),
        resume_ramp_ms=0,
    )
    check_view(view)
    return view


def _slot_actual_w(
    owner: int | None, states: dict[int, JobState], active: dict[int, int], bare: int, idle: int
) -> int:
    if owner is None:
        return bare
    return active[owner] if states[owner] is JobState.RUNNING else idle


def _slot_reserved_w(owner: int | None, active: dict[int, int], bare: int, idle: int) -> int:
    return bare if owner is None else max(active[owner], idle)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_view(view: ClusterView) -> None:
    """Raise ValueError unless the view's structure, power and plans agree.

    Checks what policies rely on and what the engine's view guarantees: one allocation
    entry per live job, slots and allocations that name each other, node and facility draw
    recomputed from slots, the event status, and plans that name allocated jobs.
    """
    names = [spec.tenant for spec in view.tenants]
    _require(len(names) == len(set(names)) > 0, "Tenant names must be nonempty and unique")
    _require(
        [name.encode("utf-8") for name in names] == sorted(name.encode("utf-8") for name in names),
        "Tenants must be in UTF-8 order",
    )
    quotas = {spec.tenant: spec.quota_gpus for spec in view.tenants}
    owner_of_node = {node: spec.tenant for spec in view.tenants for node in spec.node_ids}
    nodes = {node.node_id: node for node in view.nodes}
    _require(len(nodes) == len(view.nodes), "Node IDs must be unique")
    _require(set(nodes) == set(owner_of_node), "Nodes must partition the tenants")
    for spec in view.tenants:
        capacity = sum(len(nodes[node].slot_job_ids) for node in spec.node_ids)
        _require(capacity == spec.quota_gpus, f"Tenant {spec.tenant} quota is not its capacity")

    jobs = {job.job_id: job for job in view.jobs}
    _require(len(jobs) == len(view.jobs), "Job IDs must be unique")
    _require([job.job_id for job in view.jobs] == sorted(jobs), "Jobs must be ordered by job ID")
    allocations = {entry.job_id: entry for entry in view.allocations}
    _require(len(allocations) == len(view.allocations), "Allocation job IDs must be unique")
    _require(set(allocations) == set(jobs), "Every live job needs exactly one allocation entry")

    occupied: dict[tuple[int, int], int] = {}
    for job in view.jobs:
        entry = allocations[job.job_id]
        _require(job.state in LIVE, f"Job {job.job_id} is not live")
        _require(job.tenant in quotas, f"Job {job.job_id} names an unknown tenant")
        _require(1 <= job.gpus <= quotas[job.tenant], f"Job {job.job_id} does not fit its quota")
        _require(entry.active_gpu_w >= 0, f"Job {job.job_id} has negative active draw")
        held = job.gpus if job.state in ALLOCATED else 0
        _require(len(entry.allocation) == held, f"Job {job.job_id} holds the wrong slot count")
        for node_id, slot in entry.allocation:
            node = nodes.get(node_id)
            _require(
                node is not None
                and node.tenant == job.tenant
                and 0 <= slot < len(node.slot_job_ids)
                and node.slot_job_ids[slot] == job.job_id
                and (node_id, slot) not in occupied,
                f"Job {job.job_id} allocation disagrees with node occupancy",
            )
            occupied[node_id, slot] = job.job_id
        _require(job.power_w == job.gpus * entry.active_gpu_w, f"Job {job.job_id} power_w")
        freeable = 0
        if held:
            node = nodes[entry.allocation[0][0]]
            freeable = job.gpus * (
                max(entry.active_gpu_w, node.allocated_idle_w) - node.bare_idle_w
            )
        _require(job.freeable_w == freeable, f"Job {job.job_id} freeable_w")
        _require(0 <= job.state_enter_ms <= view.now_ms, f"Job {job.job_id} entered in future")
        _require(job.submit_ms <= job.state_enter_ms, f"Job {job.job_id} entered before submit")
        # Cumulative executed time: retained progress plus every rolled-back interval.
        _require(job.elapsed_ms >= job.progress_ms, f"Job {job.job_id} elapsed")
        _require(job.predicted_service_ms >= 1, f"Job {job.job_id} needs a positive prediction")
        _require(
            job.est_remaining_ms == max(0, job.predicted_service_ms - job.progress_ms),
            f"Job {job.job_id} estimate disagrees with progress",
        )
        _require(0 <= job.since_ckpt_ms <= job.progress_ms, f"Job {job.job_id} checkpoint progress")
        if job.state is JobState.CHECKPOINTING:
            _require(
                job.checkpoint_end_ms is not None and job.checkpoint_end_ms >= view.now_ms,
                f"Checkpointing job {job.job_id} needs a future checkpoint end",
            )
        else:
            _require(job.checkpoint_end_ms is None, f"Job {job.job_id} is not checkpointing")
        if job.state is JobState.PAUSED:
            _require(job.pause_cause_event_id is not None, f"Paused job {job.job_id} needs a cause")

    states = {job.job_id: job.state for job in view.jobs}
    active = {entry.job_id: entry.active_gpu_w for entry in view.allocations}
    for node in view.nodes:
        _require(node.tenant == owner_of_node[node.node_id], f"Node {node.node_id} owner")
        _require(node.state is NodeState.ON, f"Node {node.node_id} must be on without draining")
        _require(
            len(node.slot_reserved_for) == len(node.slot_job_ids)
            and all(entry is None for entry in node.slot_reserved_for)
            and node.wake_reserved_for is None,
            f"Node {node.node_id} has reservations without draining",
        )
        bare, idle = node.bare_idle_w, node.allocated_idle_w
        _require(node.bare_idle_w <= node.allocated_idle_w, f"Node {node.node_id} idle draw order")
        for slot, owner in enumerate(node.slot_job_ids):
            if owner is not None:
                _require(
                    occupied.get((node.node_id, slot)) == owner,
                    f"Node {node.node_id} slot {slot} owner holds no such allocation",
                )
        _require(
            node.actual_power_w
            == node.host_w
            + sum(_slot_actual_w(owner, states, active, bare, idle) for owner in node.slot_job_ids),
            f"Node {node.node_id} actual draw disagrees with its slots",
        )
        _require(
            node.reserved_power_w
            == node.host_w
            + sum(_slot_reserved_w(owner, active, bare, idle) for owner in node.slot_job_ids),
            f"Node {node.node_id} reserved draw disagrees with its slots",
        )
    _require(
        view.power_w == sum(node.actual_power_w for node in view.nodes), "Facility actual draw"
    )
    _require(
        view.reserved_power_w == sum(node.reserved_power_w for node in view.nodes),
        "Facility reserved draw",
    )

    event = view.active_event
    if event is None:
        _require(view.cap_w is None and view.announced_target_w is None, "Cap without an event")
        _require(not view.pause_plans, "Pause plans without an event")
    else:
        _require(event.notice_ms <= event.start_ms < event.end_ms, "Event times must be ordered")
        _require(event.notice_ms <= view.now_ms < event.end_ms, "View is outside its event")
        # Notice runs before the cap starts at the same instant, so an event with no lead
        # is still announced, not active, when its notice callback sees now == start.
        if view.announced_target_w is not None:
            _require(
                view.announced_target_w == event.target_w
                and view.cap_w is None
                and view.now_ms <= event.start_ms,
                "A noticed event announces its target and imposes no cap",
            )
        else:
            _require(
                view.cap_w == event.target_w and view.now_ms >= event.start_ms,
                "An active event imposes its target as the cap",
            )
    planned = [plan.job_id for plan in view.pause_plans]
    _require(len(planned) == len(set(planned)), "One plan per job")
    for plan in view.pause_plans:
        job = jobs.get(plan.job_id)
        # A job released early by a reused periodic checkpoint keeps its plan until the
        # deadline is audited.
        _require(
            job is not None
            and (
                job.state in ALLOCATED
                or (job.state is JobState.PAUSED and job.state_enter_ms < plan.deadline_ms)
            ),
            f"Plan for {plan.job_id} needs a live gang or an early pause",
        )
        assert job is not None and event is not None
        _require(plan.cause_event_id == event.event_id, f"Plan for {plan.job_id} cause")
        _require(plan.deadline_ms >= view.now_ms, f"Plan for {plan.job_id} deadline has passed")
        begin = plan.checkpoint_begin_ms
        _require(
            begin is None or begin <= plan.deadline_ms, f"Plan for {plan.job_id} begins too late"
        )
        if job.state is JobState.RUNNING:
            # A job still restoring at its planned begin cannot start the checkpoint; it
            # runs on from the end of its restore and pauses at the deadline.
            _require(
                begin is None or begin > view.now_ms or job.state_enter_ms >= begin,
                f"Running job {plan.job_id} would already be checkpointing",
            )

    completed = [(entry.completed_ms, entry.job_id) for entry in view.new_completions]
    _require(completed == sorted(completed), "Completions must be ordered")
    _require(
        len({entry.job_id for entry in view.new_completions}) == len(completed),
        "Completions must be unique",
    )
    for entry in view.new_completions:
        _require(entry.job_id not in jobs, f"Completed job {entry.job_id} is still live")
        _require(entry.completed_ms <= view.now_ms, f"Job {entry.job_id} completes in future")
        _require(
            entry.predicted_service_ms >= 1 and entry.observed_service_ms >= 1,
            f"Completion {entry.job_id} needs positive service",
        )
    _require(
        [entry.tenant for entry in view.tenant_usage] == names
        and all(entry.attained_gpu_ms >= 0 for entry in view.tenant_usage),
        "Tenant usage needs one nonnegative row per tenant, in UTF-8 order",
    )
    _require(not view.drain_empty_nodes and view.resume_ramp_ms >= 0, "Draining is off")


@st.composite
def cluster_views(
    draw: st.DrawFn,
    *,
    status: EventStatus | None = None,
    tenant_specs: Sequence[TenantSpec] | None = None,
    max_tenants: int = 3,
    max_nodes: int = 2,
    max_jobs: int = 12,
    max_completions: int = 12,
    first_completion_id: int = 1000,
) -> ClusterView:
    """Random consistent views at one callback, with no event, during notice, or during
    an event. Plans exist only during notice, as notice-time plans are audited at the
    start; deferred jobs exist only while an event is announced or active.

    Live job IDs are below 1000. Completed jobs take IDs from ``first_completion_id``
    upward, so a sequence of views can give each callback distinct completions.
    """
    if first_completion_id < 1000:
        raise ValueError("Completed job IDs must not collide with live job IDs")
    if tenant_specs is None:
        names = draw(
            st.lists(st.sampled_from(TENANT_NAMES), min_size=1, max_size=max_tenants, unique=True)
        )
        specs = tenants(*((name, draw(st.integers(1, max_nodes))) for name in names))
    else:
        specs = tuple(sorted(tenant_specs, key=lambda spec: spec.tenant.encode("utf-8")))
        names = [spec.tenant for spec in specs]
    bare = draw(st.integers(0, 60))
    power = replace(
        POWER,
        bare_idle_w=bare,
        allocated_idle_w=draw(st.integers(bare, 120)),
        host_w=draw(st.sampled_from((0, 560))),
    )
    chosen: EventStatus = (
        status if status is not None else draw(st.sampled_from(("notice", "active", "none")))
    )
    notice = draw(st.integers(0, 10**8))
    start = notice + draw(st.integers(1 if chosen == "notice" else 0, 7_200_000))
    end = start + draw(st.integers(1, 21_600_000))
    event: CurtailmentEvent | None = None
    if chosen == "none":
        now = draw(st.integers(0, 10**9))
    else:
        event = CurtailmentEvent(1, notice, start, end, 0)
        now = draw(
            st.integers(notice, start - 1) if chosen == "notice" else st.integers(start, end - 1)
        )

    states = [
        JobState.RUNNING,
        JobState.CHECKPOINTING,
        JobState.RESTORING,
        JobState.QUEUED,
        JobState.PAUSED,
    ]
    if event is not None:
        states.append(JobState.DEFERRED)
    slots: dict[int, list[int | None]] = {
        node: [None] * GPUS_PER_NODE for spec in specs for node in spec.node_ids
    }
    drafts: list[JobDraft] = []
    for job_id in sorted(draw(st.lists(st.integers(0, 999), max_size=max_jobs, unique=True))):
        spec = draw(st.sampled_from(specs))
        gpus = draw(
            st.one_of(
                st.sampled_from(
                    sorted({1, 2, 4, 8, spec.quota_gpus} & set(range(1, spec.quota_gpus + 1)))
                ),
                st.integers(1, spec.quota_gpus),
            )
        )
        state = draw(st.sampled_from(states))
        allocation = place(spec, slots, gpus) if state in ALLOCATED else None
        if state in ALLOCATED and allocation is None:
            state = JobState.QUEUED
        for node, slot in allocation or ():
            slots[node][slot] = job_id
        predicted = draw(st.integers(1, 10**8))
        progress = 0
        saved = 0
        if state not in (JobState.QUEUED, JobState.DEFERRED):
            progress = draw(st.integers(0, 2 * predicted))
            saved = (
                draw(st.integers(0, progress))
                if state in (JobState.RUNNING, JobState.CHECKPOINTING)
                else progress
            )
        stall = draw(st.integers(1 if state is JobState.CHECKPOINTING else 0, 3_600_000))
        entered = draw(st.integers(0, now))
        drafts.append(
            JobDraft(
                job_id=job_id,
                tenant=spec.tenant,
                gpus=gpus,
                state=state,
                active_gpu_w=active_gpu_w(draw(st.integers(0, 1000)), power),
                submit_ms=draw(st.integers(0, entered)),
                state_enter_ms=entered,
                predicted_service_ms=predicted,
                progress_ms=progress,
                rollback_ms=draw(st.integers(0, 10**8)),
                saved_progress_ms=saved,
                ckpt_stall_ms=stall,
                restore_ms=draw(st.integers(0, 120_000)),
                priority_tier=draw(st.integers(0, 2)),
                checkpoint_end_ms=(
                    now + draw(st.integers(1, stall)) if state is JobState.CHECKPOINTING else None
                ),
                pause_cause_event_id=(
                    draw(st.sampled_from((1, 0)) if event is not None else st.just(0))
                    if state is JobState.PAUSED
                    else None
                ),
                allocation=allocation,
            )
        )

    plans: list[PausePlanView] = []
    if event is not None and chosen == "notice":
        allocated = [draft.job_id for draft in drafts if draft.state in ALLOCATED]
        planned = draw(st.lists(st.sampled_from(allocated), unique=True)) if allocated else []
        by_id = {draft.job_id: index for index, draft in enumerate(drafts)}
        for job_id in planned:
            draft = drafts[by_id[job_id]]
            begin: int | None = None
            if draft.state is JobState.RUNNING and draft.ckpt_stall_ms < start - now:
                begin = start - draft.ckpt_stall_ms
            elif draft.state is JobState.CHECKPOINTING:
                # The plan's own signal checkpoint: it began at or before now and ends at start.
                stall = draw(st.integers(start - now, start - notice))
                drafts[by_id[job_id]] = replace(draft, ckpt_stall_ms=stall, checkpoint_end_ms=start)
                begin = start - stall
            plans.append(pause_plan(job_id, event, checkpoint_begin_ms=begin))

    completions: list[CompletionObservation] = []
    for job_id in draw(
        st.lists(
            st.integers(first_completion_id, first_completion_id + 999),
            max_size=max_completions,
            unique=True,
        )
    ):
        observed = draw(st.integers(1, 10**7))
        noisy = draw(st.booleans())
        completions.append(
            CompletionObservation(
                job_id=job_id,
                tenant=draw(st.sampled_from(names)),
                completed_ms=draw(st.integers(0, now)),
                predicted_service_ms=draw(st.integers(1, 10**7)) if noisy else observed,
                observed_service_ms=observed,
            )
        )
    completions.sort(key=lambda entry: (entry.completed_ms, entry.job_id))
    usage = tuple(TenantUsageView(spec.tenant, draw(st.integers(0, 10**12))) for spec in specs)

    def build(target: CurtailmentEvent | None) -> ClusterView:
        return cluster_view(
            specs,
            drafts,
            now_ms=now,
            event=target,
            plans=plans,
            new_completions=completions,
            tenant_usage=usage,
            power=power,
        )

    view = build(event)
    if event is None:
        return view
    # Targets from zero (infeasible) to just above the reserved draw (nothing to shed).
    target = view.reserved_power_w * draw(st.integers(0, 1100)) // 1000
    return build(replace(event, target_w=target))
