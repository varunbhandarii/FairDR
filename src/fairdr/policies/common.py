"""Machinery shared by FairDR and the greedy-rank baselines.

Throughput-greedy must return exactly FairDR's actions at eta = 0, so the preview, score,
rank, prune, resume order and fallback window exist once, here, and are never copied.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState, NodeState, PausePlanView
from fairdr.policies.api import (
    Action,
    CancelPause,
    ClusterView,
    CompletionObservation,
    JobView,
    Pause,
    Resume,
)

RANK_DIGITS = 24
"""Significant digits kept when ranking scores; ties then break on (tenant bytes, job_id)."""

_CONTEXT = Context(prec=50, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)
_RANK_CONTEXT = Context(prec=RANK_DIGITS, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)
_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))


def _require_int(name: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _preview(
    view: ClusterView,
    selection: Sequence[int],
    deadline_ms: int,
    exclude_plan_job_ids: Sequence[int] = (),
) -> int:
    if view.drain_empty_nodes:
        raise NotImplementedError("Node-draining power projection is not implemented")
    _require_int("deadline_ms", deadline_ms, minimum=view.now_ms)
    nodes = {node.node_id: node for node in view.nodes}
    jobs = {job.job_id: job for job in view.jobs}
    allocations = {allocation.job_id: allocation for allocation in view.allocations}
    if len(nodes) != len(view.nodes) or len(jobs) != len(view.jobs):
        raise ValueError("Node and job IDs must be unique")
    if len(allocations) != len(view.allocations):
        raise ValueError("Allocation job IDs must be unique")
    if sum(node.reserved_power_w for node in view.nodes) != view.reserved_power_w:
        raise ValueError("Node reservations must sum to facility reserved power")
    selected = set(selection)
    for identifier in (*selection, *exclude_plan_job_ids):
        _require_int("job_id", identifier)
    excluded = set(exclude_plan_job_ids)
    selected.update(
        plan.job_id
        for plan in view.pause_plans
        if plan.deadline_ms <= deadline_ms and plan.job_id not in excluded
    )
    if selected.difference(jobs):
        raise ValueError("Preview selection or due plan names an unknown live job")
    relief = 0
    for job_id in sorted(selected):
        allocation = allocations.get(job_id)
        if allocation is None:
            if jobs[job_id].state in _ALLOCATED:
                raise ValueError("An allocated job is missing its allocation view")
            continue
        seen: set[tuple[int, int]] = set()
        for node_id, slot in allocation.allocation:
            node = nodes.get(node_id)
            if (
                node is None
                or not 0 <= slot < len(node.slot_job_ids)
                or node.slot_job_ids[slot] != job_id
                or (node_id, slot) in seen
            ):
                raise ValueError("Allocation and node occupancy disagree")
            seen.add((node_id, slot))
            relief += max(allocation.active_gpu_w, node.allocated_idle_w) - node.bare_idle_w
    result = view.reserved_power_w - relief
    if result < 0:
        raise ValueError("A release cannot free more than facility reserved power")
    return result


def projected_reserved_w(
    view: ClusterView,
    selection: Sequence[int],
    *,
    deadline_ms: int,
    exclude_plan_job_ids: Sequence[int] = (),
) -> int:
    """Reserved facility draw at the deadline if every job in ``selection`` were paused.

    Starts from reserved power with all existing plans and wakes, credits no predicted
    completions, and applies the deterministic drain rule while the projection exceeds the
    announced target. The engine's admission guard uses this same function.
    ``exclude_plan_job_ids`` withdraws only the listed existing plans from this preview;
    an explicitly selected job remains selected even when its old plan is excluded.
    Plans with a deadline later than ``deadline_ms`` have no effect on this preview.
    """
    return _preview(view, selection, deadline_ms, exclude_plan_job_ids)


def marginal_relief_w(
    view: ClusterView,
    selection: Sequence[int],
    job_id: int,
    *,
    deadline_ms: int,
    exclude_plan_job_ids: Sequence[int] = (),
) -> int:
    """Reduction in projected reserved draw from adding ``job_id`` to ``selection``."""
    return projected_reserved_w(
        view, selection, deadline_ms=deadline_ms, exclude_plan_job_ids=exclude_plan_job_ids
    ) - projected_reserved_w(
        view,
        (*selection, job_id),
        deadline_ms=deadline_ms,
        exclude_plan_job_ids=exclude_plan_job_ids,
    )


def _estimated_cost(
    job: JobView, view: ClusterView, deadline_ms: int, *, fallback: bool
) -> tuple[int, int, int]:
    """Return (extra delay, overhead, early pause) in integer milliseconds."""
    _require_int("deadline_ms", deadline_ms, minimum=view.now_ms)
    if job.state not in _ALLOCATED:
        raise ValueError("Only allocated jobs are pause candidates")
    event = view.active_event
    if event is None:
        raise ValueError("Scoring requires an announced or active event")
    lead = deadline_ms - view.now_ms
    stall = lost = early = 0
    if job.state is JobState.RUNNING:
        if lead >= job.ckpt_stall_ms:
            stall = job.ckpt_stall_ms
        else:
            lost = job.since_ckpt_ms + (lead if fallback else min(lead, job.est_remaining_ms))
    elif job.state is JobState.CHECKPOINTING:
        end = job.checkpoint_end_ms
        if end is None or end < view.now_ms:
            raise ValueError("A checkpointing job needs its observed checkpoint end")
        if end > deadline_ms:
            lost = job.since_ckpt_ms
        elif end < deadline_ms - job.ckpt_stall_ms:
            stall = job.ckpt_stall_ms
        else:
            early = deadline_ms - end
    overhead = stall + lost + job.restore_ms
    return max(0, event.end_ms - deadline_ms) + early + overhead, overhead, early


def greedy_score(
    job: JobView,
    view: ClusterView,
    relief_w: int,
    *,
    weight: Decimal,
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> Decimal:
    """``p_j / (w_i * delta_j + lambda * c_j)``; fallback mode switches to GPU-ms currency."""
    _require_int("relief_w", relief_w, minimum=1)
    if not weight.is_finite() or weight < 1:
        raise ValueError("A tenant weight must be finite and at least one")
    delay, overhead, early = _estimated_cost(job, view, deadline_ms, fallback=fallback)
    with localcontext(_CONTEXT):
        cost = Decimal(job.gpus * overhead)
        if fallback:
            assert view.active_event is not None
            hold = max(0, view.active_event.end_ms - deadline_ms) + early
            denominator = weight * Decimal(job.gpus * hold) + cost
        else:
            if job.predicted_service_ms <= 0:
                raise ValueError("Predicted useful service must be positive")
            delta = Decimal(delay) / Decimal(
                max(job.predicted_service_ms, config.slowdown_floor_ms)
            )
            if config.queue_aware:
                delta += _queue_penalty(job, view, delay, deadline_ms, config)
            denominator = weight * delta + config.lambda_per_gpu_ms * cost
        if denominator == 0:
            return Decimal("Infinity")
        score = Decimal(relief_w) / denominator
        if not score.is_finite() or score < 0:
            raise ValueError("Score must be finite and nonnegative")
        return score


def _queue_penalty(
    job: JobView, view: ClusterView, delay_ms: int, deadline_ms: int, config: FairDRConfig
) -> Decimal:
    """Price a head that becomes resource-feasible but cap-blocked after a release."""
    queued = [
        head
        for head in view.jobs
        if head.tenant == job.tenant and head.state in (JobState.QUEUED, JobState.DEFERRED)
    ]
    if not queued:
        return Decimal(0)
    head = min(queued, key=lambda entry: (entry.submit_ms, entry.job_id))
    metadata = next((a for a in view.allocations if a.job_id == head.job_id), None)
    if metadata is None:
        raise ValueError("Queue-aware scoring needs active-power metadata for the queue head")
    selected = {job.job_id}
    selected.update(plan.job_id for plan in view.pause_plans if plan.deadline_ms <= deadline_ms)
    nodes = sorted(
        (node for node in view.nodes if node.tenant == head.tenant and node.state is NodeState.ON),
        key=lambda n: n.node_id,
    )
    free = [
        sum(
            (owner is None or owner in selected) and reserved in (None, head.job_id)
            for owner, reserved in zip(node.slot_job_ids, node.slot_reserved_for, strict=True)
        )
        for node in nodes
    ]
    width = max((len(node.slot_job_ids) for node in nodes), default=0)
    if width == 0:
        return Decimal(0)
    whole, remainder = divmod(head.gpus, width)
    available = list(free)
    for _ in range(whole):
        if width not in available:
            return Decimal(0)
        available.remove(width)
    if remainder and not any(count >= remainder for count in available):
        return Decimal(0)
    cap = view.cap_w if view.cap_w is not None else view.announced_target_w
    if cap is None:
        return Decimal(0)
    # ON homogeneous nodes share the configured idle draw; placement cannot change it.
    idle = nodes[0].bare_idle_w
    admitted = projected_reserved_w(view, (job.job_id,), deadline_ms=deadline_ms)
    admitted += head.gpus * (metadata.active_gpu_w - idle)
    if admitted <= cap:
        return Decimal(0)
    return Decimal(delay_ms) / Decimal(max(head.predicted_service_ms, config.slowdown_floor_ms))


def rank_key(score: Decimal, job: JobView) -> tuple[Decimal, bytes, int]:
    """Descending score at RANK_DIGITS, then tenant UTF-8 bytes, then job_id."""
    if score.is_nan() or score < 0:
        raise ValueError("Rank requires a nonnegative score or positive zero-cost infinity")
    with localcontext(_RANK_CONTEXT):
        rounded = +score
    return rounded.copy_negate(), job.tenant.encode("utf-8"), job.job_id


def select_greedy(
    view: ClusterView,
    *,
    target_w: int,
    deadline_ms: int,
    weights: Mapping[str, Decimal],
    candidates: Sequence[int],
    config: FairDRConfig,
    fallback: bool,
) -> tuple[int, ...]:
    """Pick by rescored greedy rank until the projection is compliant, in selection order."""
    _require_int("target_w", target_w)
    jobs = {job.job_id: job for job in view.jobs}
    remaining = set(candidates)
    if len(remaining) != len(candidates) or remaining.difference(jobs):
        raise ValueError("Candidate IDs must be unique known jobs")
    selected: list[int] = []
    while projected_reserved_w(view, selected, deadline_ms=deadline_ms) > target_w:
        ranked = []
        for job_id in sorted(remaining):
            job = jobs[job_id]
            if job.state not in _ALLOCATED:
                continue
            relief = marginal_relief_w(view, selected, job_id, deadline_ms=deadline_ms)
            if relief <= 0:
                continue
            scoring_view = replace(
                view,
                pause_plans=(
                    *view.pause_plans,
                    *(
                        PausePlanView(
                            identifier,
                            view.active_event.event_id if view.active_event else 0,
                            deadline_ms,
                            None,
                        )
                        for identifier in selected
                    ),
                ),
            )
            score = greedy_score(
                job,
                scoring_view,
                relief,
                weight=weights[job.tenant],
                deadline_ms=deadline_ms,
                config=config,
                fallback=fallback,
            )
            rank, tenant, identifier = rank_key(score, job)
            ranked.append(
                ((rank, -relief if score.is_infinite() else 0, tenant, identifier), job_id)
            )
        if not ranked:
            break
        chosen = min(ranked)[1]
        selected.append(chosen)
        remaining.remove(chosen)
    return tuple(selected)


def prune(
    view: ClusterView, selection: Sequence[int], *, target_w: int, deadline_ms: int
) -> tuple[int, ...]:
    """Drop, in reverse selection order, any victim whose removal stays compliant."""
    result = list(selection)
    if len(set(result)) != len(result):
        raise ValueError("Victim IDs must be unique")
    changed = True
    while changed:
        changed = False
        for job_id in tuple(reversed(result)):
            reduced = [entry for entry in result if entry != job_id]
            if projected_reserved_w(view, reduced, deadline_ms=deadline_ms) <= target_w:
                result = reduced
                changed = True
    return tuple(result)


def update_observations(
    window: tuple[CompletionObservation, ...],
    new: Sequence[CompletionObservation],
    *,
    size: int,
) -> tuple[CompletionObservation, ...]:
    """Most recent ``size`` unique completions, ordered by (completed_ms, job_id)."""
    _require_int("size", size, minimum=1)
    by_id: dict[int, CompletionObservation] = {}
    for observation in (*window, *new):
        _require_int("job_id", observation.job_id)
        _require_int("predicted_service_ms", observation.predicted_service_ms, minimum=1)
        _require_int("observed_service_ms", observation.observed_service_ms, minimum=1)
        _require_int("completed_ms", observation.completed_ms)
        prior = by_id.get(observation.job_id)
        if prior is not None and prior != observation:
            raise ValueError("Conflicting completion observations for the same job")
        by_id[observation.job_id] = observation
    return tuple(
        sorted(by_id.values(), key=lambda entry: (entry.completed_ms, entry.job_id))[-size:]
    )


def prediction_fallback(window: tuple[CompletionObservation, ...], config: FairDRConfig) -> bool:
    """True when at least the minimum samples exist and mean relative error exceeds the
    threshold strictly. Recomputed in every callback, never cached across callbacks."""
    validated = update_observations((), window, size=config.residual_window)
    if len(validated) != len(window):
        raise ValueError("Fallback window must contain unique observations within its size limit")
    if len(window) < config.residual_min_samples:
        return False
    mean = sum(
        (
            Fraction(
                abs(entry.predicted_service_ms - entry.observed_service_ms),
                max(entry.observed_service_ms, config.slowdown_floor_ms),
            )
            for entry in window
        ),
        Fraction(0),
    ) / len(window)
    return mean > Fraction(config.residual_threshold)


def resume_order(view: ClusterView, *, weights: Mapping[str, Decimal]) -> tuple[int, ...]:
    """Eligible PAUSED jobs (no pending plan) by descending tenant weight, then
    (state_enter_ms, tenant bytes, job_id); at equal weights this is the baseline default."""
    planned = {plan.job_id for plan in view.pause_plans}
    eligible = [
        job for job in view.jobs if job.state is JobState.PAUSED and job.job_id not in planned
    ]
    return tuple(
        job.job_id
        for job in sorted(
            eligible,
            key=lambda job: (
                weights[job.tenant].copy_negate(),
                job.state_enter_ms,
                job.tenant.encode("utf-8"),
                job.job_id,
            ),
        )
    )


def signal_actions(
    view: ClusterView,
    event: CurtailmentEvent,
    *,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> list[Action]:
    """Shared notice-time victim selection; state updates remain in the policy."""
    view = replace(view, active_event=event, announced_target_w=event.target_w)
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = tuple(
        job.job_id for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
    )
    selected = select_greedy(
        view,
        target_w=event.target_w,
        deadline_ms=event.start_ms,
        weights=weights,
        candidates=candidates,
        config=config,
        fallback=fallback,
    )
    return [
        Pause(job_id)
        for job_id in prune(view, selected, target_w=event.target_w, deadline_ms=event.start_ms)
    ]


def headroom_actions(
    view: ClusterView,
    *,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> list[Action]:
    """Re-prune cancellable notice plans, shed deficits, otherwise request resumes."""
    event = view.active_event
    if event is None or view.now_ms >= event.end_ms:
        return [Resume(job_id) for job_id in resume_order(view, weights=weights)]
    actions: list[Action] = []
    deadline = max(view.now_ms, event.start_ms)
    if view.now_ms < event.start_ms:
        cancellable = tuple(
            plan.job_id
            for plan in view.pause_plans
            if plan.cause_event_id == event.event_id
            and view.now_ms
            < (
                plan.checkpoint_begin_ms
                if plan.checkpoint_begin_ms is not None
                else plan.deadline_ms
            )
        )
        base = replace(
            view,
            pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancellable),
        )
        kept = prune(base, cancellable, target_w=event.target_w, deadline_ms=deadline)
        cancelled = set(cancellable).difference(kept)
        actions.extend(CancelPause(job_id) for job_id in cancellable if job_id in cancelled)
        view = replace(
            view,
            pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancelled),
        )
    if projected_reserved_w(view, (), deadline_ms=deadline) > event.target_w:
        planned = {plan.job_id for plan in view.pause_plans}
        candidates = tuple(
            job.job_id for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
        )
        selected = select_greedy(
            view,
            target_w=event.target_w,
            deadline_ms=deadline,
            weights=weights,
            candidates=candidates,
            config=config,
            fallback=fallback,
        )
        selected = prune(view, selected, target_w=event.target_w, deadline_ms=deadline)
        return [*actions, *(Pause(job_id) for job_id in selected)]
    return [*actions, *(Resume(job_id) for job_id in resume_order(view, weights=weights))]
