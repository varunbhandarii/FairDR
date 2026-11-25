"""EASY backfill arithmetic shared by the engine's dispatcher and the policies' previews.

Pure functions of free-slot counts and estimated releases, so the engine (from its
columns) and a policy (from its view) compute the same reservation.
"""

from collections.abc import Iterable, Mapping, Sequence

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
    """
    counts = dict(free)
    pending = sorted(releases)
    cursor = 0
    for time in sorted({now_ms, *(entry[0] for entry in pending)}):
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
    free: dict[int, int] = {}
    releases: list[tuple[int, int, int]] = []
    for node in tenant_nodes:
        if node.state is NodeState.WAKING:
            continue
        free[node.node_id] = 0
        if node.state is NodeState.OFF:
            releases.append((view.now_ms + view.wake_ms, node.node_id, len(node.slot_job_ids)))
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
        estimate = corrected_estimate(
            scheduler_estimate(job.scheduler_estimate_ms), job.progress_ms
        )
        end = max(view.now_ms, begins) + estimate - job.progress_ms
        releases.extend((end, node_id, 1) for node_id, _ in allocation.allocation)
    return earliest_start(free, releases, view.now_ms, head.gpus, width)
