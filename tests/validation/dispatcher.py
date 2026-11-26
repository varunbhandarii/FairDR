"""An independent zero-event dispatcher, written from the specification, not the engine.

It replays a workload with no curtailment events and returns each job's first start and
finish. Semantics (simulator specification, section 5 and 5.1):

* Each tenant runs its own partition of equal-width nodes, all ON (no events, no draining).
* At one instant, completions free their GPUs first, then periodic checkpoints end, then
  arrivals join their tenant's queue in (submit, job ID) order, then one dispatch pass runs.
  Job ends and arrivals request a pass; under EASY so do checkpoint ends.
* The pass visits tenants in UTF-8 byte order. ``fifo`` is strict first-come first-served:
  the head starts if it can be placed, else the tenant's queue blocks.
* ``easy``: when the head is blocked it gets a reservation (T, N), the first projected time
  at which its gang fits, from the free slots now and each allocated job's estimated end;
  later queued jobs start now if their best-fit gang fits now and, when it uses a node of
  N, ``now + e_j <= B``. ``B`` is ``T``, or ``T - wake_ms`` when N holds an OFF node, which
  the head wakes only once the rest of its gang is free (``backfill_bound``). Without
  events no node is ever OFF, so here ``B = T``. The reservation is computed once per
  tenant per pass.
* Estimates: ``e_j`` is ``scheduler_estimate_ms`` or the 14-day limit ``L``. A running job
  with useful work ``p`` is expected to need ``c(e, p) = max(p, min(L, e * 2^k))`` in total,
  ``k`` the least with ``e * 2^k > p`` or ``e * 2^k >= L``; its estimated end is
  ``max(now, b) + c - p`` with ``b`` the end of a stall it is in, else now.
* Placement: a gang of at most one node's width goes to the fitting node with the fewest
  free GPUs, ties to the lowest node ID; a wider gang takes the lowest-numbered entirely
  free nodes plus, for a remainder, the best-fitting other node.
* A job runs ``R_j = S_j + stall x floor((S_j - 1) / interval)``: it takes a periodic
  checkpoint each time its progress since the last one reaches the interval, except at
  completion.
"""

import heapq
from collections.abc import Sequence
from dataclasses import dataclass

from fairdr.model.inputs import JobSpec, TenantSpec
from fairdr.model.records import NodeSpec

DISPATCH = ("fifo", "easy")
LIMIT_MS = 1_209_600_000
"""The 14-day limit ``L`` (simulator section 5.1)."""


@dataclass(frozen=True, slots=True)
class Replay:
    """First start and finish per job ID; ``None`` when not reached before the horizon."""

    start_ms: dict[int, int | None]
    finish_ms: dict[int, int | None]


def runtime_ms(job: JobSpec) -> int:
    if job.ckpt_interval_ms is None:
        return job.service_ms
    return job.service_ms + job.ckpt_stall_ms * ((job.service_ms - 1) // job.ckpt_interval_ms)


def progress_ms(job: JobSpec, start: int, now: int) -> tuple[int, int | None]:
    """Useful work done by ``now`` and, if the job is in a periodic stall, the stall's end."""
    elapsed = now - start
    interval = job.ckpt_interval_ms
    if interval is None:
        return elapsed, None
    count = (job.service_ms - 1) // interval
    cycle = interval + job.ckpt_stall_ms
    if elapsed >= count * cycle:
        return elapsed - count * job.ckpt_stall_ms, None
    rounds, into = divmod(elapsed, cycle)
    if into < interval:
        return rounds * interval + into, None
    return (rounds + 1) * interval, start + (rounds + 1) * cycle


def corrected_ms(estimate: int, done: int) -> int:
    """``c(e, p)``: the estimate doubled until it exceeds the work done, capped at ``L``."""
    value = estimate
    while not (value > done or value >= LIMIT_MS):
        value *= 2
    return max(done, min(LIMIT_MS, value))


def estimate_ms(job: JobSpec) -> int:
    return LIMIT_MS if job.scheduler_estimate_ms is None else job.scheduler_estimate_ms


def _place(job: JobSpec, free: dict[int, int], width: int) -> dict[int, int] | None:
    """GPUs taken per node, or None if the gang does not fit on ``free``."""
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


def backfill_bound(start_ms: int, nodes: set[int], off: set[int], wake_ms: int) -> int:
    """When a job backfilled onto a node of the head's reservation ``(start_ms, nodes)``
    must end: the reserved start, or ``wake_ms`` earlier when ``nodes`` holds an OFF node
    (simulator section 5.1)."""
    return start_ms - wake_ms if nodes & off else start_ms


OFF: set[int] = set()
"""OFF nodes: none, since only an event's cap drains nodes."""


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
    width = nodes[0].gpu_count if nodes else 1
    free = {
        t.tenant: {n.node_id: n.gpu_count for n in nodes if n.tenant == t.tenant} for t in tenants
    }
    order = sorted((t.tenant for t in tenants), key=lambda name: name.encode("utf-8"))
    queues: dict[str, list[JobSpec]] = {name: [] for name in order}
    arrivals = sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))
    ends: list[tuple[int, int]] = []  # (finish, job ID)
    stalls: list[int] = []  # periodic checkpoint ends; they request a pass under EASY
    running: dict[int, tuple[JobSpec, int, dict[int, int]]] = {}  # job ID: (job, start, gang)
    start: dict[int, int | None] = {job.job_id: None for job in jobs}
    finish: dict[int, int | None] = dict(start)

    def admit(job: JobSpec, taken: dict[int, int], now: int) -> None:
        for node, count in taken.items():
            free[job.tenant][node] -= count
        running[job.job_id] = (job, now, taken)
        start[job.job_id] = now
        heapq.heappush(ends, (now + runtime_ms(job), job.job_id))
        if dispatch == "easy" and job.ckpt_interval_ms is not None:
            cycle = job.ckpt_interval_ms + job.ckpt_stall_ms
            for index in range(1, (job.service_ms - 1) // job.ckpt_interval_ms + 1):
                heapq.heappush(stalls, now + index * cycle)

    def reservation(tenant: str, head: JobSpec, now: int) -> tuple[int, set[int]] | None:
        released: dict[int, dict[int, int]] = {now: {}}
        for job, began, taken in running.values():
            if job.tenant != tenant:
                continue
            done, stall_end = progress_ms(job, began, now)
            end = max(now, stall_end or now) + corrected_ms(estimate_ms(job), done) - done
            for node, count in taken.items():
                released.setdefault(end, {})
                released[end][node] = released[end].get(node, 0) + count
        projected = dict(free[tenant])
        for time in sorted(released):
            for node, count in released[time].items():
                projected[node] += count
            taken = _place(head, projected, width)
            if taken is not None:
                return time, set(taken)
        return None

    position = 0
    while True:
        upcoming = [ends[0][0]] if ends else []
        if stalls:
            upcoming.append(stalls[0])
        if position < len(arrivals):
            upcoming.append(arrivals[position].submit_ms)
        if not upcoming or min(upcoming) >= horizon_ms:
            break  # run_until(H) leaves events at H pending
        now = min(upcoming)
        while ends and ends[0][0] == now:
            _, job_id = heapq.heappop(ends)
            job, _, taken = running.pop(job_id)
            for node, count in taken.items():
                free[job.tenant][node] += count
            finish[job_id] = now
        while stalls and stalls[0] == now:
            heapq.heappop(stalls)
        while position < len(arrivals) and arrivals[position].submit_ms == now:
            queues[arrivals[position].tenant].append(arrivals[position])
            position += 1
        for tenant in order:
            queue = queues[tenant]
            while queue:
                taken = _place(queue[0], free[tenant], width)
                if taken is None:
                    break  # the head is blocked for resources
                admit(queue.pop(0), taken, now)
            if dispatch != "easy" or len(queue) < 2:
                continue
            reserved = reservation(tenant, queue[0], now)
            if reserved is None:
                continue
            until, nodes_reserved = reserved
            bound = backfill_bound(until, nodes_reserved, OFF, 0)
            for job in list(queue[1:]):
                taken = _place(job, free[tenant], width)
                if taken is None:
                    continue
                if set(taken) & nodes_reserved and now + estimate_ms(job) > bound:
                    continue
                queue.remove(job)
                admit(job, taken, now)
    return Replay(start, finish)
