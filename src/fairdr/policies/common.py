"""Machinery shared by FairDR and the greedy-rank baselines.

Throughput-greedy must return exactly FairDR's actions at eta = 0, so the preview, score,
rank, prune, resume order and fallback window exist once, here, and are never copied.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState, NodeState, NodeView, PausePlanView
from fairdr.policies.api import (
    Action,
    CancelPause,
    ClusterView,
    CompletionObservation,
    JobView,
    Pause,
    Resume,
)
from fairdr.policies.backfill import easy_reservation, scheduler_estimate, wake_bound

RANK_DIGITS = 24
"""Significant digits kept when ranking scores; ties then break on (tenant bytes, job_id)."""

_CONTEXT = Context(prec=50, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)
_RANK_CONTEXT = Context(prec=RANK_DIGITS, rounding=ROUND_HALF_EVEN, Emin=-999999, Emax=999999)
_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))


def _require_int(name: str, value: int, *, minimum: int = 0) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _projection_target(view: ClusterView, deadline_ms: int) -> int | None:
    event = view.active_event
    if event is not None and not event.start_ms <= deadline_ms < event.end_ms:
        return None
    return view.cap_w if view.cap_w is not None else view.announced_target_w


class _Projection:
    """One callback's immutable input plus lazily checked per-job release watts."""

    def __init__(self, view: ClusterView, deadline_ms: int) -> None:
        _require_int("deadline_ms", deadline_ms, minimum=view.now_ms)
        self.nodes = {node.node_id: node for node in view.nodes}
        self.jobs = {job.job_id: job for job in view.jobs}
        self.allocations = {allocation.job_id: allocation for allocation in view.allocations}
        if len(self.nodes) != len(view.nodes) or len(self.jobs) != len(view.jobs):
            raise ValueError("Node and job IDs must be unique")
        if len(self.allocations) != len(view.allocations):
            raise ValueError("Allocation job IDs must be unique")
        if sum(node.reserved_power_w for node in view.nodes) != view.reserved_power_w:
            raise ValueError("Node reservations must sum to facility reserved power")
        self.reserved_w = view.reserved_power_w
        self.due = {plan.job_id for plan in view.pause_plans if plan.deadline_ms <= deadline_ms}
        self.release: dict[int, int] = {}
        self.target = _projection_target(view, deadline_ms) if view.drain_empty_nodes else None
        self.drainable = tuple(
            (
                node.node_id,
                frozenset(job for job in node.slot_job_ids if job is not None),
                node.host_w + len(node.slot_job_ids) * node.bare_idle_w,
            )
            for node in sorted(view.nodes, key=lambda n: n.node_id, reverse=True)
            if self.target is not None
            and node.state is NodeState.ON
            and node.wake_reserved_for is None
            and all(owner is None for owner in node.slot_reserved_for)
        )

    def _release_w(self, job_id: int) -> int:
        if job_id in self.release:
            return self.release[job_id]
        job = self.jobs.get(job_id)
        if job is None:
            raise ValueError("Preview selection or due plan names an unknown live job")
        allocation = self.allocations.get(job_id)
        if allocation is None:
            if job.state in _ALLOCATED:
                raise ValueError("An allocated job is missing its allocation view")
            return 0
        relief = 0
        seen: set[tuple[int, int]] = set()
        for node_id, slot in allocation.allocation:
            node = self.nodes.get(node_id)
            if (
                node is None
                or not 0 <= slot < len(node.slot_job_ids)
                or node.slot_job_ids[slot] != job_id
                or (node_id, slot) in seen
            ):
                raise ValueError("Allocation and node occupancy disagree")
            seen.add((node_id, slot))
            relief += max(allocation.active_gpu_w, node.allocated_idle_w) - node.bare_idle_w
        self.release[job_id] = relief
        return relief

    def selected(self, selection: Sequence[int], excluded: Sequence[int] = ()) -> set[int]:
        for identifier in (*selection, *excluded):
            _require_int("job_id", identifier)
        return self.due.difference(excluded).union(selection)

    def evaluate(self, selected: set[int]) -> tuple[int, set[int]]:
        result = self.reserved_w - sum(self._release_w(job_id) for job_id in sorted(selected))
        drained: set[int] = set()
        if self.target is not None:
            for node_id, owners, idle_w in self.drainable:
                if result <= self.target:
                    break
                if owners.issubset(selected):
                    result -= idle_w
                    drained.add(node_id)
        if result < 0:
            raise ValueError("A release cannot free more than facility reserved power")
        return result, drained

    def projected(self, selection: Sequence[int] = (), excluded: Sequence[int] = ()) -> int:
        """``projected_reserved_w`` for this projection's view and deadline."""
        return self.evaluate(self.selected(selection, excluded))[0]

    def relief(self, selection: Sequence[int], job_id: int, excluded: Sequence[int] = ()) -> int:
        """``marginal_relief_w`` for this projection's view and deadline."""
        selected = self.selected(selection, excluded)
        _require_int("job_id", job_id)
        return self.evaluate(selected)[0] - self.evaluate(selected | {job_id})[0]

    def reliefs(self, selected: set[int], job_ids: Sequence[int]) -> tuple[int, ...]:
        """Each job's marginal relief on top of ``selected``, a set from ``selected()``.

        Equal job by job to ``evaluate(selected)[0] - evaluate(selected | {job})[0]``. The
        selection's release and the nodes one more release could empty are found once, so
        the cost per job grows with neither the selection nor the node count.
        """
        before = self.evaluate(selected)[0]
        released = self.reserved_w - sum(self._release_w(job_id) for job_id in sorted(selected))
        # A node drains with one more release only if it misses at most that job's slots.
        near: list[tuple[int, int | None]] = []
        if self.target is not None:
            for _, owners, idle_w in self.drainable:
                missing = owners.difference(selected)
                if len(missing) <= 1:
                    near.append((idle_w, next(iter(missing), None)))
        result: list[int] = []
        for job_id in job_ids:
            if job_id in selected:
                result.append(0)
                continue
            value = released - self._release_w(job_id)
            if self.target is not None:
                for idle_w, owner in near:
                    if value <= self.target:
                        break
                    if owner is None or owner == job_id:
                        value -= idle_w
            if value < 0:
                raise ValueError("A release cannot free more than facility reserved power")
            result.append(before - value)
        return tuple(result)


ReservedProjection = _Projection
"""Public name for building one projection per callback and evaluating many selections."""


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
    projection = _Projection(view, deadline_ms)
    return projection.evaluate(projection.selected(selection, exclude_plan_job_ids))[0]


def marginal_relief_w(
    view: ClusterView,
    selection: Sequence[int],
    job_id: int,
    *,
    deadline_ms: int,
    exclude_plan_job_ids: Sequence[int] = (),
) -> int:
    """Reduction in projected reserved draw from adding ``job_id`` to ``selection``."""
    projection = _Projection(view, deadline_ms)
    selected = projection.selected(selection, exclude_plan_job_ids)
    _require_int("job_id", job_id)
    return projection.evaluate(selected)[0] - projection.evaluate(selected | {job_id})[0]


def projected_admission_w(
    view: ClusterView,
    job_id: int,
    placement: Sequence[tuple[int, int]],
    *,
    deadline_ms: int,
    selection: Sequence[int] = (),
) -> int:
    """Reserved facility draw at ``deadline_ms`` if ``job_id`` were admitted on ``placement``.

    The engine's admission guard admits exactly when this is at most the current or
    announced target. It starts from reserved draw less the release of every plan due by
    the deadline and of every job in ``selection`` (paused hypothetically), adds the job's
    running reservation on every placed slot not already reserved for it, and adds the
    promised reserved draw of every OFF node it must wake. The drain rule then runs only
    while the event is announced and not yet active: ON nodes in descending node ID, while
    the projection exceeds the announced target, each drained only if it is empty after the
    due pauses, holds no reservation and is not in ``placement``. An admission under an
    active cap gets no drain credit, because drains then happen only after releases.
    ``projected_reserved_w`` keeps its drain credit for pause selection.
    """
    projection = _Projection(view, deadline_ms)
    selected = projection.selected(selection)
    _require_int("job_id", job_id)
    metadata = next((entry for entry in view.allocations if entry.job_id == job_id), None)
    if metadata is None or job_id not in projection.jobs:
        raise ValueError("The admitted job needs its live view and active-power metadata")
    result = view.reserved_power_w - sum(projection._release_w(job) for job in sorted(selected))
    by_node: dict[int, list[int]] = {}
    for node_id, slot in placement:
        node = projection.nodes.get(node_id)
        if (
            node is None
            or node.tenant != projection.jobs[job_id].tenant
            or not 0 <= slot < len(node.slot_job_ids)
            or slot in by_node.get(node_id, ())
            or node.slot_job_ids[slot] not in (None, *selected)
            or node.slot_reserved_for[slot] not in (None, job_id)
        ):
            raise ValueError("Placement must name distinct free slots of the job's tenant")
        by_node.setdefault(node_id, []).append(slot)
    for node_id, slots in by_node.items():
        node = projection.nodes[node_id]
        result += _placement_w(
            node, slots, metadata.active_gpu_w, job_id, wakes=node.state is NodeState.OFF
        )
    target = _projection_target(view, deadline_ms)
    if view.drain_empty_nodes and view.cap_w is None and target is not None:
        for node in sorted(view.nodes, key=lambda entry: entry.node_id, reverse=True):
            if result <= target:
                break
            if (
                node.node_id in by_node
                or node.state is not NodeState.ON
                or node.wake_reserved_for is not None
                or any(owner is not None for owner in node.slot_reserved_for)
            ):
                continue
            if {owner for owner in node.slot_job_ids if owner is not None}.issubset(selected):
                result -= node.host_w + len(node.slot_job_ids) * node.bare_idle_w
    return result


def _placement_w(
    node: NodeView, slots: Sequence[int], active_gpu_w: int, job_id: int, *, wakes: bool
) -> int:
    """Reserved draw a placement adds on one node: the job's running reservation on each
    slot not already reserved for it, or the promised draw of a node it must wake."""
    increment = max(active_gpu_w, node.allocated_idle_w) - node.bare_idle_w
    if wakes:
        promised = node.host_w + len(node.slot_job_ids) * node.bare_idle_w
        return max(node.waking_node_w, promised + len(slots) * increment)
    return increment * sum(node.slot_reserved_for[slot] != job_id for slot in slots)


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
    elif job.state is JobState.RESTORING:
        restore_end = job.state_enter_ms + job.restore_ms
        if max(view.now_ms, restore_end) <= deadline_ms - job.ckpt_stall_ms:
            stall = job.ckpt_stall_ms
        else:
            running_ms = max(0, deadline_ms - max(view.now_ms, restore_end))
            lost = running_ms if fallback else min(running_ms, job.est_remaining_ms)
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
    extra_cost: Decimal = Decimal(0),
) -> Decimal:
    """``p_j / (w_i * delta_j + lambda * c_j + extra)``; fallback mode switches to GPU-ms
    currency. ``extra_cost`` is a caller's added cost in the same currency, zero for every
    policy but the horizon planner."""
    _require_int("relief_w", relief_w, minimum=1)
    if not weight.is_finite() or weight < 1:
        raise ValueError("A tenant weight must be finite and at least one")
    if not extra_cost.is_finite() or extra_cost < 0:
        raise ValueError("An extra cost must be finite and nonnegative")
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
        if extra_cost:
            denominator += extra_cost
        if denominator == 0:
            return Decimal("Infinity")
        score = Decimal(relief_w) / denominator
        if not score.is_finite() or score < 0:
            raise ValueError("Score must be finite and nonnegative")
        return score


def _queue_penalty(
    job: JobView, view: ClusterView, delay_ms: int, deadline_ms: int, config: FairDRConfig
) -> Decimal:
    head = _blocked_head(job, view, deadline_ms)
    if head is None:
        return Decimal(0)
    return Decimal(delay_ms) / Decimal(max(head.predicted_service_ms, config.slowdown_floor_ms))


def _blocked_head(job: JobView, view: ClusterView, deadline_ms: int) -> JobView | None:
    """The FIFO head if its prospective placement or wake fits slots but fails the cap."""
    cap = _projection_target(view, deadline_ms)
    if cap is None:
        return None
    queued = [
        head
        for head in view.jobs
        if head.tenant == job.tenant and head.state in (JobState.QUEUED, JobState.DEFERRED)
    ]
    if not queued:
        return None
    head = min(queued, key=lambda entry: (entry.submit_ms, entry.job_id))
    metadata = next((a for a in view.allocations if a.job_id == head.job_id), None)
    if metadata is None:
        raise ValueError("Queue-aware scoring needs active-power metadata for the queue head")
    projection = _Projection(view, deadline_ms)
    selected = projection.selected((job.job_id,))
    nodes = sorted(
        (node for node in view.nodes if node.tenant == head.tenant), key=lambda node: node.node_id
    )
    reserved = tuple(
        (node.node_id, slot)
        for node in nodes
        for slot, owner in enumerate(node.slot_reserved_for)
        if owner == head.job_id
    )
    if view.cap_w is not None:
        # Under an active cap the engine drains after every release, so the hypothetical
        # pause's drains happen before dispatch prices the head: apply the drain rule to the
        # post-release state, make drained nodes wake, and give the admission no further
        # drain credit.
        admitted, drained = projection.evaluate(selected)
        if len(reserved) == head.gpus:
            return head if admitted > cap else None
        active = _head_placement(
            head.gpus, head.job_id, nodes, selected, drained, view.drain_empty_nodes
        )
        if active is None:
            return None
        for node, slots, wakes in active:
            admitted += _placement_w(node, slots, metadata.active_gpu_w, head.job_id, wakes=wakes)
        return head if admitted > cap else None
    if len(reserved) == head.gpus:
        placement: tuple[tuple[int, int], ...] = reserved
    else:
        # At notice only an OFF node must wake: a placement keeps its node ON, so the
        # cap-start drains credited by projected_admission_w never include the head's nodes.
        chosen = _head_placement(
            head.gpus, head.job_id, nodes, selected, set(), view.drain_empty_nodes
        )
        if chosen is None:
            return _backfill_candidate(job, view, head, queued, nodes, selected, deadline_ms)
        placement = tuple((node.node_id, slot) for node, slots, _ in chosen for slot in slots)
    admitted = projected_admission_w(
        view, head.job_id, placement, deadline_ms=deadline_ms, selection=(job.job_id,)
    )
    return head if admitted > cap else None


def _backfill_candidate(
    job: JobView,
    view: ClusterView,
    head: JobView,
    queued: Sequence[JobView],
    nodes: Sequence[NodeView],
    selected: set[int],
    deadline_ms: int,
) -> JobView | None:
    """Under EASY dispatch, the first later queued job that would backfill behind a head
    blocked for resources if power allowed: it fits on ON nodes now (with the candidate
    paused) and does not delay the head's reservation (on its nodes it ends by
    ``wake_bound``). It is returned when its admission, priced like any other, fails the
    cap.

    Under the default ``deferred_backfill``, a DEFERRED head stops its tenant's backfill.
    Under ``"reserved"`` it does not. A deferred head that keeps a gang (or a wake) is
    itself the job the cap blocks, so only one with no gang even with wakes reaches here;
    the engine reconsiders such a cap-deferred head and backfills behind it as a head
    blocked for resources, with the ordinary reservation used below. (A view does not say
    whether a policy holds the deferral; no shipped policy defers.)"""
    cap = _projection_target(view, deadline_ms)
    if view.dispatch != "easy" or cap is None:
        return None
    if head.state is not JobState.QUEUED and view.deferred_backfill != "reserved":
        return None
    reservation = easy_reservation(view, head.job_id, (job.job_id,))
    if reservation is None:
        return None
    start, reserved = reservation
    off = (node.node_id for node in view.nodes if node.state is NodeState.OFF)
    bound = wake_bound(start, reserved, off, view.wake_ms)
    later = sorted(
        (
            entry
            for entry in queued
            if entry.job_id != head.job_id and entry.state is JobState.QUEUED
        ),
        key=lambda entry: (entry.submit_ms, entry.job_id),
    )
    for candidate in later:
        chosen = _head_placement(candidate.gpus, candidate.job_id, nodes, selected, set(), False)
        if chosen is None:
            continue
        placement = tuple((node.node_id, slot) for node, slots, _ in chosen for slot in slots)
        estimate = scheduler_estimate(candidate.scheduler_estimate_ms)
        if any(node_id in reserved for node_id, _ in placement) and (
            view.now_ms + estimate > bound
        ):
            continue
        admitted = projected_admission_w(
            view, candidate.job_id, placement, deadline_ms=deadline_ms, selection=(job.job_id,)
        )
        return candidate if admitted > cap else None
    return None


def _head_placement(
    gpus: int,
    job_id: int,
    nodes: Sequence[NodeView],
    selected: set[int],
    drained: set[int],
    allow_wake: bool,
) -> list[tuple[NodeView, tuple[int, ...], bool]] | None:
    """Whole nodes followed by best-fit remainder; request the fewest OFF nodes."""
    if not nodes:
        return None
    width = len(nodes[0].slot_job_ids)
    available = []
    for node in nodes:
        wakes = node.state is NodeState.OFF or node.node_id in drained
        if node.state is NodeState.WAKING or (wakes and not allow_wake):
            continue
        free = tuple(
            slot
            for slot, (owner, reservation) in enumerate(
                zip(node.slot_job_ids, node.slot_reserved_for, strict=True)
            )
            if (owner is None or owner in selected) and reservation in (None, job_id)
        )
        available.append((node, free, wakes))
    whole, remainder = divmod(gpus, width) if gpus > width else (0, gpus)
    full = sorted(
        (entry for entry in available if len(entry[1]) == width),
        key=lambda entry: (entry[2], entry[0].node_id),
    )
    if len(full) < whole:
        return None
    result = full[:whole]
    if remainder:
        used = {node.node_id for node, _, _ in result}
        fitting = [
            entry
            for entry in available
            if entry[0].node_id not in used and len(entry[1]) >= remainder
        ]
        if not fitting:
            return None
        node, slots, wakes = min(
            fitting,
            key=lambda entry: (entry[2], 0 if entry[2] else len(entry[1]), entry[0].node_id),
        )
        result.append((node, slots[:remainder], wakes))
    return result


type ExtraCost = Callable[[int, tuple[int, ...]], Decimal]
"""``(candidate, selection so far)`` to a cost added to that candidate's denominator."""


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
    projection: ReservedProjection | None = None,
    extra: ExtraCost | None = None,
) -> tuple[int, ...]:
    """Pick by rescored greedy rank until the projection is compliant, in selection order.

    ``projection``, when given, must be ``ReservedProjection(view, deadline_ms)``; passing
    it lets one callback reuse a single projection for selection and pruning. ``extra``
    adds a per-candidate cost to each score's denominator.
    """
    _require_int("target_w", target_w)
    return _greedy_picks(
        view,
        projection,
        (),
        target_w=target_w,
        deadline_ms=deadline_ms,
        weights=weights,
        candidates=candidates,
        config=config,
        fallback=fallback,
        extra=extra,
    )


def greedy_pick(
    view: ClusterView,
    projection: ReservedProjection,
    selection: Sequence[int],
    pool: Sequence[int],
    *,
    deadline_ms: int,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> int | None:
    """The greedy-rank maximum over ``pool`` given ``selection``, or None when no job in the
    pool frees anything. The selection is scored as plans due at ``deadline_ms``, exactly as
    select_greedy scores its own earlier picks; ``projection`` is that of ``view``."""
    before = projection.projected(selection)
    taken = set(selection)
    remaining = tuple(job_id for job_id in pool if job_id not in taken)
    if before == 0 or not remaining:
        return None
    picked = _greedy_picks(
        view,
        projection,
        tuple(selection),
        target_w=before - 1,
        deadline_ms=deadline_ms,
        weights=weights,
        candidates=remaining,
        config=config,
        fallback=fallback,
    )
    return picked[0] if picked else None


def _greedy_picks(
    view: ClusterView,
    projection: ReservedProjection | None,
    initial: tuple[int, ...],
    *,
    target_w: int,
    deadline_ms: int,
    weights: Mapping[str, Decimal],
    candidates: Sequence[int],
    config: FairDRConfig,
    fallback: bool,
    extra: ExtraCost | None = None,
) -> tuple[int, ...]:
    """The rescored greedy loop. ``initial`` jobs count as plans due at the deadline."""
    jobs = {job.job_id: job for job in view.jobs} if projection is None else projection.jobs
    remaining = set(candidates)
    if len(remaining) != len(candidates) or remaining.difference(jobs):
        raise ValueError("Candidate IDs must be unique known jobs")
    if projection is None:
        projection = _Projection(view, deadline_ms)
    projected_selection = projection.selected(initial)
    selected: list[int] = []
    cache: dict[
        int, tuple[tuple[int, Decimal, bool, Decimal], tuple[Decimal, int, bytes, int]]
    ] = {}
    while projection.evaluate(projected_selection)[0] > target_w:
        scoring_view = view
        if config.queue_aware and not fallback and (initial or selected):
            event_id = view.active_event.event_id if view.active_event else 0
            scoring_view = replace(
                view,
                pause_plans=view.pause_plans
                + tuple(
                    PausePlanView(identifier, event_id, deadline_ms, None)
                    for identifier in (*initial, *selected)
                ),
            )
        order = [job_id for job_id in sorted(remaining) if jobs[job_id].state in _ALLOCATED]
        ranked = []
        for job_id, relief in zip(
            order, projection.reliefs(projected_selection, order), strict=True
        ):
            if relief <= 0:
                continue
            job = jobs[job_id]
            blocked = (
                config.queue_aware
                and not fallback
                and (_blocked_head(job, scoring_view, deadline_ms) is not None)
            )
            added = Decimal(0) if extra is None else extra(job_id, (*initial, *selected))
            key = (relief, weights[job.tenant], blocked, added)
            prior = cache.get(job_id)
            if prior is None or prior[0] != key:
                score = greedy_score(
                    job,
                    scoring_view,
                    relief,
                    weight=key[1],
                    deadline_ms=deadline_ms,
                    config=config,
                    fallback=fallback,
                    extra_cost=added,
                )
                rank, tenant, identifier = rank_key(score, job)
                prior = key, (rank, -relief if score.is_infinite() else 0, tenant, identifier)
                cache[job_id] = prior
            ranked.append((prior[1], job_id))
        if not ranked:
            break
        chosen = min(ranked)[1]
        selected.append(chosen)
        projected_selection.add(chosen)
        remaining.remove(chosen)
    return tuple(selected)


def prune(
    view: ClusterView,
    selection: Sequence[int],
    *,
    target_w: int,
    deadline_ms: int,
    projection: ReservedProjection | None = None,
) -> tuple[int, ...]:
    """Drop, in reverse selection order, any victim whose removal stays compliant.

    ``projection``, when given, must be ``ReservedProjection(view, deadline_ms)``.
    """
    result = list(selection)
    if len(set(result)) != len(result):
        raise ValueError("Victim IDs must be unique")
    if not result:
        return ()
    if projection is None:
        projection = _Projection(view, deadline_ms)
    changed = True
    while changed:
        changed = False
        for job_id in tuple(reversed(result)):
            reduced = [entry for entry in result if entry != job_id]
            if projection.projected(reduced) <= target_w:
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


def _greedy_victims(
    view: ClusterView,
    *,
    target_w: int,
    deadline_ms: int,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> tuple[int, ...]:
    """Greedy picks over the unplanned allocated jobs, then the prune, on one projection."""
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = tuple(
        job.job_id for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
    )
    _require_int("target_w", target_w)
    projection = _Projection(view, deadline_ms)
    selected = select_greedy(
        view,
        target_w=target_w,
        deadline_ms=deadline_ms,
        weights=weights,
        candidates=candidates,
        config=config,
        fallback=fallback,
        projection=projection,
    )
    return prune(view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection)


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
    return [
        Pause(job_id)
        for job_id in _greedy_victims(
            view,
            target_w=event.target_w,
            deadline_ms=event.start_ms,
            weights=weights,
            config=config,
            fallback=fallback,
        )
    ]


type VictimSelection = Callable[[ClusterView, int, int], Sequence[int]]
"""``(view, target_w, deadline_ms)`` to the new victims, in selection order, after pruning."""

type ResumeOrder = Callable[[ClusterView], Sequence[int]]
"""``view`` to the eligible PAUSED jobs in the order their Resume actions are returned."""

type PlanReprune = Callable[[ClusterView, tuple[int, ...], int, int], Sequence[int]]
"""``(view without the withdrawable plans, those plans in selection order, target_w,
deadline_ms)`` to the plans to keep."""


def reprune_plans(
    view: ClusterView, plans: tuple[int, ...], target_w: int, deadline_ms: int
) -> tuple[int, ...]:
    """FairDR's prune over the withdrawable plans, the default re-prune."""
    return prune(view, plans, target_w=target_w, deadline_ms=deadline_ms)


def headroom_actions(
    view: ClusterView,
    *,
    select: VictimSelection,
    resume: ResumeOrder,
    reprune: PlanReprune = reprune_plans,
) -> list[Action]:
    """The one headroom skeleton, for FairDR and every baseline.

    Outside an event, or once it has ended, request every resume in ``resume`` order.
    During notice, re-prune this event's withdrawable plans with ``reprune`` and cancel the
    dropped ones. If the projection still exceeds the target, return only those
    cancellations and Pause actions for the victims ``select`` returns; otherwise also
    request every eligible resume.
    """
    event = view.active_event
    if event is None or view.now_ms >= event.end_ms:
        return [Resume(job_id) for job_id in resume(view)]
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
        kept = reprune(base, cancellable, event.target_w, deadline)
        cancelled = set(cancellable).difference(kept)
        actions.extend(CancelPause(job_id) for job_id in cancellable if job_id in cancelled)
        view = replace(
            view,
            pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancelled),
        )
    if projected_reserved_w(view, (), deadline_ms=deadline) > event.target_w:
        return [*actions, *(Pause(job_id) for job_id in select(view, event.target_w, deadline))]
    return [*actions, *(Resume(job_id) for job_id in resume(view))]


def greedy_headroom_actions(
    view: ClusterView,
    *,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> list[Action]:
    """FairDR's headroom callback (throughput-greedy's at unit weights): greedy extra
    victims, FairDR's prune and re-prune, and the shared resume order."""

    def select(current: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
        return _greedy_victims(
            current,
            target_w=target_w,
            deadline_ms=deadline_ms,
            weights=weights,
            config=config,
            fallback=fallback,
        )

    return headroom_actions(
        view, select=select, resume=lambda current: resume_order(current, weights=weights)
    )
