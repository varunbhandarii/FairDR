"""EASY backfill arithmetic shared by the engine's dispatcher and the policies' previews.

Pure functions of free-slot counts and estimated releases, so the engine (from its
columns) and a policy (from its view) compute the same reservation.
"""

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from fairdr.model.records import JobState, NodeState
from fairdr.policies.api import ClusterView

SCHEDULER_LIMIT_MS = 1_209_600_000
"""The 14-day run-time limit, the scheduler's estimate for a job without its own."""


def scheduler_estimate(estimate_ms: int | None) -> int:
    """The scheduler's run-time estimate: the job's own, else the 14-day limit."""
    return SCHEDULER_LIMIT_MS if estimate_ms is None else estimate_ms


def corrected_estimate(estimate_ms: int, progress_ms: int) -> int:
    """A running job's estimate, corrected once it has been outlived.

    A job whose useful work has reached its estimate gets the estimate doubled until it
    exceeds the work done, capped at the 14-day limit (the prediction correction of
    Tsafrir, Etsion and Feitelson, 2007). The corrected estimate is at most twice the work
    done, so an overdue job still releases its slots soon in the reservation, rather than
    now (which would forbid every backfill on its nodes) or after 14 days (which would turn
    its nodes back into strict FIFO). A job past the limit is expected to end now."""
    estimate = estimate_ms
    while estimate <= progress_ms and estimate < SCHEDULER_LIMIT_MS:
        estimate *= 2
    return max(progress_ms, min(estimate, SCHEDULER_LIMIT_MS))


def fit_nodes(free: Mapping[int, int], gpus: int, width: int) -> frozenset[int] | None:
    """Nodes the placement rule would use given free-slot counts: the best fit (fewest
    free slots, then lowest node ID) for a gang of at most one node; otherwise whole free
    nodes in node-ID order, then a best-fit remainder."""
    if gpus <= width:
        fitting = [(count, node_id) for node_id, count in free.items() if count >= gpus]
        return frozenset((min(fitting)[1],)) if fitting else None
    whole, remainder = divmod(gpus, width)
    full = sorted(node_id for node_id, count in free.items() if count == width)
    if len(full) < whole:
        return None
    chosen = set(full[:whole])
    if remainder:
        fitting = [
            (count, node_id)
            for node_id, count in free.items()
            if node_id not in chosen and count >= remainder
        ]
        if not fitting:
            return None
        chosen.add(min(fitting)[1])
    return frozenset(chosen)


def earliest_start(
    free: Mapping[int, int],
    releases: Iterable[tuple[int, int, int]],
    now_ms: int,
    gpus: int,
    width: int,
) -> tuple[int, frozenset[int]] | None:
    """The first time, from ``now_ms``, at which a gang of ``gpus`` fits, and its nodes.

    ``free`` holds each available node's free slots now; ``releases`` holds
    ``(time, node_id, slots)`` that free later. Nodes absent from ``free`` never count.
    A release dated before ``now_ms`` counts as free from ``now_ms``, so passing a later
    bound as ``now_ms`` gives the first fit at or after that bound.
    """
    counts = dict(free)
    pending = sorted(releases)
    cursor = 0
    for time in sorted({now_ms, *(entry[0] for entry in pending if entry[0] > now_ms)}):
        while cursor < len(pending) and pending[cursor][0] <= time:
            _, node_id, slots = pending[cursor]
            if node_id in counts:
                counts[node_id] += slots
            cursor += 1
        nodes = fit_nodes(counts, gpus, width)
        if nodes is not None:
            return time, nodes
    return None


_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))


def wake_bound(start_ms: int, nodes: frozenset[int], off: Iterable[int], wake_ms: int) -> int:
    """When a backfilled job on a node of a head's reservation ``(start_ms, nodes)`` must
    end: the reserved start, or ``wake_ms`` earlier when ``nodes`` holds an OFF node. The
    head wakes OFF nodes only once the rest of its gang is free, so a job still on that rest
    after ``start_ms - wake_ms`` would postpone the wake, and the head's start, by up to
    ``wake_ms``. OFF nodes count as free only from now plus ``wake_ms``, so the bound is
    never before now."""
    return start_ms - wake_ms if nodes & set(off) else start_ms


def deferral_end(view: ClusterView) -> int:
    """When a DEFERRED head's deferral ends at the latest: the end of the announced or
    active event, whose CAP_END clears every deferral, whether the cap or a policy holds it.

    The engine's events have a single end, so the cap end and the event end coincide. No
    admission guard applies after it until the next event's notice, which the calendar
    never places before it; a resume ramp would delay only paused jobs, never admissions."""
    if view.active_event is None:
        raise ValueError("A deferred head needs an announced or active event")
    return view.active_event.end_ms


def easy_reservation(
    view: ClusterView, head_id: int, selection: Sequence[int] = ()
) -> tuple[int, frozenset[int]] | None:
    """The engine's EASY reservation for a blocked head, computed from a policy view.

    Jobs in ``selection`` are taken as paused now, so their slots are free from now.
    Allocated jobs release at their estimated end (see the simulator specification,
    section 5.1); a view carries no diagnostic holds, which occur only outside events.
    """
    jobs = {job.job_id: job for job in view.jobs}
    head = jobs[head_id]
    paused = set(selection)
    tenant_nodes = [node for node in view.nodes if node.tenant == head.tenant]
    width = len(tenant_nodes[0].slot_job_ids)
    start = view.now_ms
    free: dict[int, int] = {}
    releases: list[tuple[int, int, int]] = []
    for node in tenant_nodes:
        if node.state is NodeState.WAKING:
            continue
        free[node.node_id] = 0
        if node.state is NodeState.OFF:
            releases.append((start + view.wake_ms, node.node_id, len(node.slot_job_ids)))
            continue
        for owner, reserved in zip(node.slot_job_ids, node.slot_reserved_for, strict=True):
            if (owner is None or owner in paused) and reserved in (None, head_id):
                free[node.node_id] += 1
    for allocation in view.allocations:
        job = jobs.get(allocation.job_id)
        if job is None or job.tenant != head.tenant or job.state not in _ALLOCATED:
            continue
        if job.job_id in paused:
            continue
        begins = view.now_ms
        if job.state is JobState.CHECKPOINTING and job.checkpoint_end_ms is not None:
            begins = job.checkpoint_end_ms
        elif job.state is JobState.RESTORING:
            begins = job.state_enter_ms + job.restore_ms
        end = max(view.now_ms, begins) + _remaining(job.scheduler_estimate_ms, job.progress_ms)
        releases.extend((end, node_id, 1) for node_id, _ in allocation.allocation)
    return earliest_start(free, releases, start, head.gpus, width)


def _remaining(estimate_ms: int | None, progress_ms: int) -> int:
    """A job's estimated remaining useful work: its corrected estimate less the work done."""
    return corrected_estimate(scheduler_estimate(estimate_ms), progress_ms) - progress_ms


def _place(free: Mapping[int, int], gpus: int, width: int) -> dict[int, int] | None:
    """``fit_nodes`` with the slots the gang takes on each chosen node."""
    if gpus <= width:
        fitting = [(count, node_id) for node_id, count in free.items() if count >= gpus]
        return {min(fitting)[1]: gpus} if fitting else None
    whole, remainder = divmod(gpus, width)
    full = sorted(node_id for node_id, count in free.items() if count == width)
    if len(full) < whole:
        return None
    taken = dict.fromkeys(full[:whole], width)
    if remainder:
        fitting = [
            (count, node_id)
            for node_id, count in free.items()
            if node_id not in taken and count >= remainder
        ]
        if not fitting:
            return None
        taken[min(fitting)[1]] = remainder
    return taken


def _place_waking(
    free: Mapping[int, int], off: Sequence[int], gpus: int, width: int
) -> tuple[dict[int, int], dict[int, int]] | None:
    """The engine's wake reservation for a gang with no placement on ON nodes: the slots it
    takes on ON nodes and on the OFF nodes it wakes. Whole nodes are wholly free ON nodes,
    then OFF nodes, each in node-ID order; a remainder, or a one-node gang, takes the
    best-fitting ON node, else the lowest OFF node."""
    awake: dict[int, int] = {}
    asleep: dict[int, int] = {}
    if gpus <= width:
        fitting = [(count, node_id) for node_id, count in free.items() if count >= gpus]
        if fitting:
            awake[min(fitting)[1]] = gpus
        elif off:
            asleep[min(off)] = gpus
        else:
            return None
        return awake, asleep
    whole, remainder = divmod(gpus, width)
    full = [(0, node_id) for node_id in sorted(n for n, c in free.items() if c == width)]
    full += [(1, node_id) for node_id in sorted(off)]
    if len(full) < whole:
        return None
    for kind, node_id in full[:whole]:
        (asleep if kind else awake)[node_id] = width
    if remainder:
        fitting = [
            (count, node_id)
            for node_id, count in free.items()
            if node_id not in awake and count >= remainder
        ]
        spare = [node_id for node_id in off if node_id not in asleep]
        if fitting:
            awake[min(fitting)[1]] = remainder
        elif spare:
            asleep[min(spare)] = remainder
        else:
            return None
    return awake, asleep


@dataclass(frozen=True, slots=True)
class DeferredReservation:
    """A DEFERRED head's reservation: its shadow time ``start_ms`` (``T``), the nodes
    ``nodes`` (``N``) it would use then, the bound ``bound_ms`` (``B``) by which a job on a
    node of ``N`` must end, and ``claims``, the ``(node_id, time)`` at which the tenant's
    paused jobs take each node before ``T``, in node order."""

    start_ms: int
    nodes: frozenset[int]
    bound_ms: int
    claims: tuple[tuple[int, int], ...] = ()

    def limits(self) -> dict[int, int]:
        """The latest end of a backfilled job on each limited node: ``B`` on ``N``, and a
        node's claim time where a paused job takes it, whichever is earlier."""
        result = dict.fromkeys(self.nodes, self.bound_ms)
        for node_id, time in self.claims:
            result[node_id] = min(result.get(node_id, time), time)
        return result


def deferred_start(
    free: Mapping[int, int],
    own: Mapping[int, int],
    off: Iterable[int],
    releases: Iterable[tuple[int, int, int]],
    resumes: Sequence[tuple[int, int]],
    start_ms: int,
    wake_ms: int,
    gpus: int,
    width: int,
) -> DeferredReservation | None:
    """A DEFERRED head's reservation, with its tenant's paused jobs resuming first; None
    when no estimated release lets the head fit.

    ``free`` holds each ON node's free slots that no job reserves, and ``own`` the free
    slots reserved for the head; ``off`` lists the OFF nodes. ``releases`` holds the
    ``(time, node_id, slots)`` of allocated jobs at their estimated ends; nodes in neither
    ``free`` nor ``off`` (WAKING nodes) never count. ``resumes`` holds the tenant's paused
    jobs in resume order as ``(gpus, run_ms)``, where ``run_ms`` is the restore time plus
    the estimated remaining work.

    From ``start_ms`` (the deferral end ``E``), at ``E`` and then at every release, the
    dispatcher's order is replayed on the projected slots: first each pending paused job,
    in order, takes its best-fit gang on ON nodes, or else wakes nodes by the engine's wake
    rule and starts ``wake_ms`` later, or else stays pending; then the head is placed by
    the same rule, counting every OFF node no paused job woke as free from ``E + wake_ms``.
    The first time it fits is ``T``, and its nodes ``N``. A later job on a node of ``N``
    must end by ``B``: ``T``, or ``T - wake_ms`` when the head would wake a node of ``N``,
    which it can do only once the rest of its gang is free. Each ON node a paused job takes
    is claimed from the first time one does, so that a backfilled job cannot push it onto
    another node.
    """
    counts = dict(free)
    claims: dict[int, int] = {}
    asleep = sorted(off)
    known = set(counts) | set(asleep)
    pending = sorted((time, node, slots) for time, node, slots in releases if node in known)
    queue = list(resumes)
    head_off_ms = start_ms + wake_ms
    time = start_ms
    while True:
        while pending and pending[0][0] <= time:
            _, node, slots = heapq.heappop(pending)
            counts[node] = counts.get(node, 0) + slots
        waiting: list[tuple[int, int]] = []
        for job_gpus, run_ms in queue:
            placed = _place(counts, job_gpus, width)
            if placed is not None:
                for node, slots in placed.items():
                    counts[node] -= slots
                    claims.setdefault(node, time)
                    heapq.heappush(pending, (time + run_ms, node, slots))
                continue
            woken = _place_waking(counts, asleep, job_gpus, width)
            if woken is None:
                waiting.append((job_gpus, run_ms))
                continue
            awake, sleeping = woken
            for node, slots in awake.items():
                counts[node] -= slots
                claims.setdefault(node, time)
                heapq.heappush(pending, (time + wake_ms + run_ms, node, slots))
            for node, slots in sleeping.items():
                asleep.remove(node)
                heapq.heappush(pending, (time + wake_ms, node, width - slots))
                heapq.heappush(pending, (time + wake_ms + run_ms, node, slots))
        queue = waiting
        candidates = dict(counts)
        for node, slots in own.items():
            candidates[node] = candidates.get(node, 0) + slots
        if time >= head_off_ms:
            for node in asleep:
                candidates[node] = width
        nodes = fit_nodes(candidates, gpus, width)
        if nodes is not None:
            bound = time - wake_ms if nodes & set(asleep) else time
            return DeferredReservation(time, nodes, bound, tuple(sorted(claims.items())))
        later = [pending[0][0]] if pending else []
        if asleep and head_off_ms > time:
            later.append(head_off_ms)
        if not later:
            return None
        time = min(later)


def deferred_reservation(view: ClusterView, head_id: int) -> DeferredReservation | None:
    """The engine's reservation for a DEFERRED head under ``deferred_backfill:
    "reserved"``, computed from a policy view (``deferred_start``).

    Allocated jobs of the tenant release at their estimated ends. Its paused jobs resume at
    the deferral end first, in the engine's order (pause time, then job ID, which is also
    every shipped policy's order within a tenant), each for its restore time plus its
    estimated remaining work; a paused job holding its own wake reservation keeps those
    reserved slots instead. A job with a pending pause plan releases its slots at the plan's
    deadline and resumes the same way, keeping its progress if a checkpoint is planned and
    rolling back to its last checkpoint otherwise.
    """
    jobs = {job.job_id: job for job in view.jobs}
    head = jobs[head_id]
    tenant_nodes = [node for node in view.nodes if node.tenant == head.tenant]
    width = len(tenant_nodes[0].slot_job_ids)
    start = max(view.now_ms, deferral_end(view))
    free: dict[int, int] = {}
    own: dict[int, int] = {}
    off: list[int] = []
    reserving: set[int] = set()
    for node in tenant_nodes:
        reserving.update(owner for owner in node.slot_reserved_for if owner is not None)
        if node.state is NodeState.WAKING:
            continue
        if node.state is NodeState.OFF:
            off.append(node.node_id)
            continue
        free[node.node_id] = sum(
            owner is None and reserved is None
            for owner, reserved in zip(node.slot_job_ids, node.slot_reserved_for, strict=True)
        )
        own[node.node_id] = sum(
            owner is None and reserved == head_id
            for owner, reserved in zip(node.slot_job_ids, node.slot_reserved_for, strict=True)
        )
    plans = {plan.job_id: plan for plan in view.pause_plans}
    releases: list[tuple[int, int, int]] = []
    resumes: list[tuple[int, int, int, int]] = []
    for allocation in view.allocations:
        job = jobs.get(allocation.job_id)
        if job is None or job.tenant != head.tenant or job.state not in _ALLOCATED:
            continue
        plan = plans.get(job.job_id)
        if plan is not None:
            kept = job.progress_ms
            if plan.checkpoint_begin_ms is None:
                kept -= job.since_ckpt_ms
            run = job.restore_ms + _remaining(job.scheduler_estimate_ms, kept)
            resumes.append((plan.deadline_ms, job.job_id, job.gpus, run))
            releases.extend((plan.deadline_ms, node_id, 1) for node_id, _ in allocation.allocation)
            continue
        begins = view.now_ms
        if job.state is JobState.CHECKPOINTING and job.checkpoint_end_ms is not None:
            begins = job.checkpoint_end_ms
        elif job.state is JobState.RESTORING:
            begins = job.state_enter_ms + job.restore_ms
        end = max(view.now_ms, begins) + _remaining(job.scheduler_estimate_ms, job.progress_ms)
        releases.extend((end, node_id, 1) for node_id, _ in allocation.allocation)
    for job in view.jobs:
        if job.tenant != head.tenant or job.state is not JobState.PAUSED:
            continue
        if job.job_id in reserving:
            continue
        run = job.restore_ms + _remaining(job.scheduler_estimate_ms, job.progress_ms)
        resumes.append((job.state_enter_ms, job.job_id, job.gpus, run))
    resumes.sort()
    return deferred_start(
        free,
        own,
        off,
        releases,
        [(gpus, run) for _, _, gpus, run in resumes],
        start,
        view.wake_ms,
        head.gpus,
        width,
    )
