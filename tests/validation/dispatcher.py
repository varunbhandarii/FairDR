"""An independent zero-event dispatcher, written from the specification, not the engine.

It replays a workload with no curtailment events and returns each job's first start and
finish. Semantics (simulator specification, dispatch and placement):

* Each tenant runs its own partition of equal-width nodes, all ON (no events, no draining).
* At one instant, completions free their GPUs first, then arrivals join their tenant's
  queue in (submit, job ID) order, then one dispatch pass runs.
* The pass visits tenants in UTF-8 byte order. ``fifo`` is strict first-come first-served:
  the head starts if it can be placed, else the tenant's queue blocks.
* Placement: a gang of at most one node's width goes to the fitting node with the fewest
  free GPUs, ties to the lowest node ID; a wider gang takes the lowest-numbered entirely
  free nodes plus, for a remainder, the best-fitting other node.
* A job runs ``R_j = S_j + stall x floor((S_j - 1) / interval)``: it takes a periodic
  checkpoint each time its progress since the last one reaches the interval, except at
  completion.

``easy`` (EASY backfill) is a dispatch option of the same pass; it is added once the
engine's backfill semantics are fixed, so that both are checked against one definition.
"""

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from fairdr.model.inputs import JobSpec, TenantSpec
from fairdr.model.records import NodeSpec

DISPATCH = ("fifo", "easy")


@dataclass(frozen=True, slots=True)
class Replay:
    """First start and finish per job ID; ``None`` when not reached before the horizon."""

    start_ms: dict[int, int | None]
    finish_ms: dict[int, int | None]


def runtime_ms(job: JobSpec) -> int:
    if job.ckpt_interval_ms is None:
        return job.service_ms
    return job.service_ms + job.ckpt_stall_ms * ((job.service_ms - 1) // job.ckpt_interval_ms)


def _place(job: JobSpec, free: dict[int, int], width: int) -> dict[int, int] | None:
    """GPUs taken per node, or None if the gang does not fit now."""
    if job.gpus <= width:
        fitting = [(count, node) for node, count in free.items() if count >= job.gpus]
        return {min(fitting)[1]: job.gpus} if fitting else None
    whole, remainder = divmod(job.gpus, width)
    empty = sorted(node for node, count in free.items() if count == width)
    if len(empty) < whole:
        return None
    taken = dict.fromkeys(empty[:whole], width)
    if remainder:
        fitting = [(c, n) for n, c in free.items() if n not in taken and c >= remainder]
        if not fitting:
            return None
        taken[min(fitting)[1]] = remainder
    return taken


def replay(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    nodes: Sequence[NodeSpec],
    horizon_ms: int,
    *,
    dispatch: str = "fifo",
) -> Replay:
    if dispatch not in DISPATCH:
        raise ValueError(f"Unknown dispatch {dispatch!r}")
    if dispatch == "easy":
        raise NotImplementedError("EASY backfill is added with the engine's backfill rules")
    width = nodes[0].gpu_count
    free = {
        t.tenant: {n.node_id: n.gpu_count for n in nodes if n.tenant == t.tenant} for t in tenants
    }
    order = sorted((t.tenant for t in tenants), key=lambda name: name.encode("utf-8"))
    queues: dict[str, list[JobSpec]] = {name: [] for name in order}
    arrivals = sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))
    ends: list[tuple[int, int]] = []  # (finish, job ID)
    held: dict[int, tuple[str, dict[int, int]]] = {}
    start: dict[int, int | None] = {job.job_id: None for job in jobs}
    finish: dict[int, int | None] = dict(start)
    position = 0
    while True:
        upcoming = [ends[0][0]] if ends else []
        if position < len(arrivals):
            upcoming.append(arrivals[position].submit_ms)
        if not upcoming or min(upcoming) >= horizon_ms:
            break  # run_until(H) leaves events at H pending
        now = min(upcoming)
        while ends and ends[0][0] == now:
            _, job_id = heapq.heappop(ends)
            tenant, taken = held.pop(job_id)
            for node, count in taken.items():
                free[tenant][node] += count
            finish[job_id] = now
        while position < len(arrivals) and arrivals[position].submit_ms == now:
            queues[arrivals[position].tenant].append(arrivals[position])
            position += 1
        for tenant in order:
            queue = queues[tenant]
            while queue:
                taken = _place(queue[0], free[tenant], width)
                if taken is None:
                    break  # strict FIFO: the head blocks its tenant's queue
                job = queue.pop(0)
                for node, count in taken.items():
                    free[tenant][node] -= count
                held[job.job_id] = (tenant, taken)
                start[job.job_id] = now
                heapq.heappush(ends, (now + runtime_ms(job), job.job_id))
    return Replay(start, finish)
