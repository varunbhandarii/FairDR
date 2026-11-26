"""R2: a CP-SAT lower bound on the best worst-tenant slowdown any schedule can reach.

The model relaxes the simulator so that every run it can produce maps to a feasible model
schedule whose objective is no larger. Its optimum, and every bound CP-SAT proves on it,
therefore lower-bounds the global-delay M1 of R1 and of every policy. The objective is the
global delay against the zero-event reference, ``A_j = C_j(H) - C_j^ref(H)``, because the
per-event forked delay has no closed form in a schedule model; R1 reports both.

Model, in integer time units of ``time_unit_ms``:

- Every run shares the zero-event run's history up to the first notice, so the model
  starts there: jobs done by then are dropped, jobs running then start at the notice with
  their remaining service, and the rest are released at their submission or the notice.
- Each job is a chain of run segments, one more than the events it can meet. A segment
  boundary is a pause: it can only fall between the event's start less two checkpoint
  stalls (a signal checkpoint, or a periodic one it reuses) and the event's end, and the
  next segment starts at least one restore later. Without a boundary the next segment is
  empty. Run time totals the service, less one unit per boundary for rounding.
- Dropped, which only removes occupancy, power or time: checkpoint stalls, the GPUs and
  power a restore holds, rollback and re-execution, node placement (one pooled GPU
  capacity per tenant) and the admission guard.
- GPUs: one cumulative resource per tenant with the tenant's GPU count before ``H`` and
  no limit after (a fixed interval over ``[0, H)`` takes up the difference).
- Power: one cumulative resource that binds only inside each cap; fixed intervals take up
  everything above the event's target. Without draining, every node's host and bare idle
  draw is a constant baseline and each running GPU adds its active draw above bare idle.
  With draining, an ON node hosts at most ``G`` GPUs, so each running GPU is charged its
  active draw plus ``host / G`` (all scaled by ``G``) and nothing else.
- FIFO starts (``fifo_starts``, on by default only for ``dispatch == "fifo"``): the first
  starts of the jobs not yet started at the first notice follow the tenant's queue order.
  EASY backfill starts later jobs ahead of a blocked head, so it turns this off. The
  resume and admission rules below hold under both dispatchers: pending resumes are tried
  before any FIFO or backfill admission, and backfill keeps no slot reservations. With
  ``deferred_backfill: "reserved"`` a deferred head's reservation holds no slots either; it
  only bounds when jobs backfilled onto its nodes must end, and those admissions still pass
  the power guard.
- Resume rule (``resume_rule``, default on): a paused job does not wait voluntarily after
  its event ends. Simulator sections 5 and 6 give three facts. At CAP_END the engine
  appends every PAUSED job to the resume requests, so each has a pending request from
  ``end + ramp`` on. Every dispatch pass, and one runs at CAP_END and at every arrival,
  end, release and wake, tries the pending resumes before any FIFO admission, and outside
  an announced or active event the power guard admits everything, so a resume fails
  only when no placement exists, counting wakes of OFF nodes and excluding other jobs'
  reservations. Placement is best-fit within the tenant's nodes: a gang of ``g <= G``
  needs one node with ``g`` free slots, a wider one ``g // G`` whole free nodes and a
  node for the remainder. Two consequences hold for every run, until the next notice:
  (A) if at some instant the other jobs of the tenant occupy or reserve at most
  ``N (G - g + 1) - 1`` GPUs (``g <= G``) or ``N - g // G - [g % G > 0]`` GPUs (wider),
  a placement exists, so the job is allocated by that instant plus a wake and runs again
  one restore later; (B) a placement for a gang implies one for any smaller gang, so a
  fresh job of the same tenant with at least as many GPUs that is admitted after
  ``end + ramp + wake`` (its request came after ``end + ramp``) cannot overtake the paused
  job by more than a wake and a restore. (A) is imposed at fixed offsets after
  ``end + ramp``; the occupancy it tests overcounts every job between its first start (or
  a wake before it) and its completion, so a real run always satisfies it on the grid.
  The rule is defeated where the relaxation "pauses" a queued job that never ran (a
  zero-length segment before a boundary uses no power), which also lets that job keep its
  FIFO place while later jobs run.
- Admission rule (``admission_rule``, off by default): a job paused at an event was
  allocated at or before that event's notice. This rests on the policies, not the engine
  alone: the admission guard admits a job during notice or an active cap only if the
  reserved draw then fits the target, guarded admissions, resumes and wakes keep it so,
  and every policy on ``main`` selects new victims (``common.headroom_actions``) only when
  the reserved projection exceeds the target and re-prunes with ``prune``, which keeps it
  at or below the target. So a job admitted after the notice is never selected at that
  event. It removes the zero-length pauses above.
  Node granularity in the capacity constraint itself is not added: a whole-node count
  per gang is implied by the pooled GPU count, and anything tighter needs per-node
  assignment (bin packing).

Time unit. Starts and durations round down to whole units and cap windows shrink to the
units wholly inside them, so a real schedule maps onto the grid without new overlaps.
The default of 60 s divides every calendar time (whole minutes) and keeps a nine-day
horizon near 13,000 units; restores of 40 and 60 s round down to 0 and 1 unit, which only
weakens the bound. Finer units tighten it at a large cost in solve time.

Objective. With ``D_j = C_j - Cbase_j >= 0`` (``Cbase_j`` the earliest completion on the
grid), a job's completion in ms is at least ``max(U C_j, E_j)``, where ``E_j`` is its exact
earliest completion (remaining service from the cut, or from arrival). The model counts
``m_j = max(10 D_j, floor(10 (E_j - U Cbase_j) / U))`` tenths of a unit, so short jobs do
not gain up to two units of rounding against the slowdown floor. Then
``x_u >= sum_j c_j m_j + k_u`` with ``c_j = U / (10 n_u max(R_j, tau))``; rounding
``K c_j`` and ``K k_u`` down (``K = 10**11``) gives an integer ``v_u <= K x_u``, the model
minimizes ``max v_u``, and a proven bound ``z`` gives the lower bound ``z / K``.
An optional lexicographic re-solve then minimizes the sum of the ``v_u`` with the
maximum fixed at stage 1's value (min-max, then min-sum). The sum-of-``k``-largest
(Ogryczak) stages were tried and dropped: on Toy 2 the second stage ignored its
deterministic limit and grew past 5 GB.

Solver. CP-SAT with a fixed seed and worker count, interleaved (deterministic) search
and a deterministic time limit per stage; a wall-clock cap is only a safety net and is
reported when reached. A stage that stops on a limit reports FEASIBLE with its proven
bound, never a truncated optimum.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from time import perf_counter_ns

from ortools.sat.python import cp_model

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.metrics.core import TAU_MS, isolated_runtime_ms
from fairdr.model.inputs import JobSpec
from fairdr.model.records import JobObservation, JobState
from fairdr.offline.objective import TenantValues
from fairdr.policies.baselines import ThroughputGreedy

TIME_UNIT_MS = 60_000
"""The default grid: one minute, which divides every calendar time."""
SCALE = 100_000_000_000
"""``K``: the objective's fixed-point scale."""
SUBUNITS = 10
"""Each job's lateness term is counted in tenths of a time unit."""
RESUME_CHECKS_MS = tuple(minutes * 60_000 for minutes in (0, 30, 60, 120, 240, 480, 960))
"""Offsets after ``end + ramp`` at which the resume rule tests the tenant's occupancy."""


@dataclass(frozen=True, slots=True)
class SolverSettings:
    """Pinned CP-SAT parameters. ``deterministic_time`` limits each stage in CP-SAT's
    deterministic seconds; ``wall_time_s`` and ``memory_mb`` are safety caps, and reaching
    the wall cap is reported because it makes that stage's result depend on the machine.
    The lexicographic re-solves after stage 1 are off by default: only stage 1 bounds M1,
    and later stages can be much harder."""

    seed: int = 0
    workers: int = 4
    deterministic_time: float = 120.0
    wall_time_s: float = 1_800.0
    memory_mb: int = 4_096
    lexicographic: bool = False


@dataclass(frozen=True, slots=True)
class StageResult:
    """One solve: its status, best objective and proven bound (scaled by ``K``).

    ``stopped_by`` names what ended a solve that is neither OPTIMAL nor INFEASIBLE: the
    deterministic limit, the wall-clock cap, or otherwise the memory cap.
    """

    stage: int
    status: str
    objective: int | None
    bound: int | None
    deterministic_time: float
    wall_time_s: float
    wall_capped: bool
    stopped_by: str = ""


@dataclass(frozen=True, slots=True)
class BoundResult:
    """R2 on one instance.

    ``lower_bound`` lower-bounds the global-delay M1 of every simulator run; it is None
    when the relaxation is infeasible or no bound was proven. ``relaxed`` holds the
    stage-1 solution's ``x_u`` with exact global delays on the grid (an optimistic,
    possibly unrealizable schedule), or None without a solution.
    """

    time_unit_ms: int
    scale: int
    fifo_starts: bool
    status: str
    lower_bound: Fraction | None
    relaxed: TenantValues | None
    stages: tuple[StageResult, ...]
    jobs: int
    intervals: int
    wall_time_ns: int
    resume_rule: bool = False
    resume_constraints: int = 0
    admission_rule: bool = False


@dataclass(slots=True)
class _Job:
    spec: JobSpec
    starts: list[cp_model.IntVar]
    sizes: list[cp_model.IntVar]
    intervals: list[cp_model.IntervalVar]
    completion: cp_model.IntVar
    base: int
    upper: int
    started: bool
    boundaries: dict[int, tuple[cp_model.IntVar, cp_model.IntVar]]
    earliest_ms: int
    """The earliest real completion: remaining service from the cut, or from arrival."""
    """Per event ID: the pause literal and the start of the segment after it."""


def _completion_ms(job: JobSpec, observation: JobObservation, horizon_ms: int) -> int:
    if observation.finish_ms is not None:
        return observation.finish_ms
    return horizon_ms + job.service_ms - observation.progress_ms


def _active_w(inputs: EngineInputs, job: JobSpec) -> int:
    return (inputs.power.gpu_tdp_w * job.active_power_frac_permille + 999) // 1000


_STATUS = {
    cp_model.OPTIMAL: "OPTIMAL",
    cp_model.FEASIBLE: "FEASIBLE",
    cp_model.INFEASIBLE: "INFEASIBLE",
    cp_model.MODEL_INVALID: "MODEL_INVALID",
}


def _chain(
    model: cp_model.CpModel,
    inputs: EngineInputs,
    spec: JobSpec,
    unit: int,
    cut_ms: int,
    observation: JobObservation | None,
    admission_rule: bool = False,
) -> _Job:
    horizon = inputs.horizon_ms // unit
    started = observation is not None and observation.state in (
        JobState.RUNNING,
        JobState.CHECKPOINTING,
    )
    if started and observation is not None:
        release = cut_ms // unit
        service = (spec.service_ms - observation.progress_ms) // unit
    else:
        release = max(spec.submit_ms, cut_ms) // unit
        service = spec.service_ms // unit
    restore = spec.restore_ms // unit
    met = sorted(
        (event for event in inputs.events if event.end_ms > max(spec.submit_ms, cut_ms)),
        key=lambda event: event.notice_ms,
    )
    upper = max(horizon, release) + service + len(met) * (restore + 1) + 1
    name = f"j{spec.job_id}"
    starts: list[cp_model.IntVar] = []
    sizes: list[cp_model.IntVar] = []
    ends: list[cp_model.IntVar] = []
    intervals: list[cp_model.IntervalVar] = []
    pauses: list[cp_model.IntVar] = []
    boundaries: dict[int, tuple[cp_model.IntVar, cp_model.IntVar]] = {}
    for index in range(len(met) + 1):
        start = model.new_int_var(release, upper, f"{name}s{index}")
        size = model.new_int_var(0, service, f"{name}p{index}")
        end = model.new_int_var(release, upper, f"{name}t{index}")
        intervals.append(model.new_interval_var(start, size, end, f"{name}r{index}"))
        if index:
            event = met[index - 1]
            previous = ends[-1]
            pause = model.new_bool_var(f"{name}z{index}")
            pauses.append(pause)
            earliest = (event.start_ms - 2 * spec.ckpt_stall_ms) // unit - 1
            model.add(previous >= earliest).only_enforce_if(pause)
            model.add(previous <= -(-event.end_ms // unit)).only_enforce_if(pause)
            model.add(start >= previous + restore).only_enforce_if(pause)
            model.add(start == previous).only_enforce_if(~pause)
            model.add(size == 0).only_enforce_if(~pause)
            boundaries[event.event_id] = (pause, start)
            if admission_rule:
                # The run this pause ends began at the last earlier pause's segment (or at
                # the first segment); that allocation must precede the event's notice.
                notice = event.notice_ms // unit
                for begin in range(index):
                    later = pauses[begin:-1]  # boundaries begin+1 .. index-1
                    guard = [pause, *(~flag for flag in later)]
                    if begin:
                        guard.append(pauses[begin - 1])
                    model.add(starts[begin] <= notice).only_enforce_if(guard)
        starts.append(start)
        sizes.append(size)
        ends.append(end)
    model.add(sum(sizes) + sum(pauses) >= service)
    if started:
        model.add(starts[0] == release)
    base = max(0, release + service - len(pauses))
    model.add(ends[-1] >= base)
    if started and observation is not None:
        earliest_ms = cut_ms + spec.service_ms - observation.progress_ms
    else:
        earliest_ms = max(spec.submit_ms, cut_ms) + spec.service_ms
    return _Job(
        spec, starts, sizes, intervals, ends[-1], base, upper, started, boundaries, earliest_ms
    )


def lower_bound(
    inputs: EngineInputs,
    reference: Sequence[JobObservation],
    exposure: frozenset[int],
    *,
    tau_ms: int = TAU_MS,
    time_unit_ms: int = TIME_UNIT_MS,
    fifo_starts: bool | None = None,
    resume_rule: bool = True,
    resume_checks_ms: Sequence[int] = RESUME_CHECKS_MS,
    admission_rule: bool = False,
    settings: SolverSettings | None = None,
) -> BoundResult:
    """R2 for ``inputs`` against its zero-event ``reference`` and exposure set.

    ``fifo_starts`` defaults to the inputs' dispatch: on for FIFO, off (and refused) for
    EASY backfill, which starts later jobs ahead of a blocked head.
    ``resume_rule`` and ``admission_rule`` add the constraints of the module docstring;
    ``resume_checks_ms`` are the offsets after ``end + ramp`` at which rule (A) tests.
    """
    settings = settings if settings is not None else SolverSettings()
    if fifo_starts is None:
        fifo_starts = inputs.dispatch == "fifo"
    elif fifo_starts and inputs.dispatch != "fifo":
        raise ValueError("FIFO first-start order holds only for FIFO dispatch, not EASY backfill")
    if type(time_unit_ms) is not int or time_unit_ms <= 0:
        raise ValueError("The time unit must be a positive integer of milliseconds")
    started = perf_counter_ns()
    unit = time_unit_ms
    horizon = inputs.horizon_ms // unit
    power = inputs.power
    if any(_active_w(inputs, job) < power.bare_idle_w for job in inputs.jobs):
        raise ValueError("The power relaxation needs active draws of at least bare idle")
    capacity_by_tenant: dict[str, int] = {}
    for node in inputs.nodes:
        capacity_by_tenant[node.tenant] = capacity_by_tenant.get(node.tenant, 0) + node.gpu_count
    width = max(node.gpu_count for node in inputs.nodes)
    if power.drain_empty_nodes:
        baseline, weight = 0, width

        def gpu_draw(draw_w: int) -> int:
            return width * draw_w + power.host_w
    else:
        baseline = sum(power.host_w + node.gpu_count * power.bare_idle_w for node in inputs.nodes)
        weight = 1

        def gpu_draw(draw_w: int) -> int:
            return draw_w - power.bare_idle_w

    caps = []
    for event in inputs.events:
        first, last = -(-event.start_ms // unit), event.end_ms // unit
        if last > first:
            caps.append((first, last, weight * (event.target_w - baseline)))
    cut_ms = min((event.notice_ms for event in inputs.events), default=0)
    prefix = engine.create_sim(replace(inputs, events=()), ThroughputGreedy(FairDRConfig()))
    engine.run_until(prefix, cut_ms)
    at_cut = {observation.job_id: observation for observation in engine.observe_jobs(prefix)}
    model = cp_model.CpModel()
    jobs = [
        _chain(model, inputs, spec, unit, cut_ms, at_cut.get(spec.job_id), admission_rule)
        for spec in sorted(inputs.jobs, key=lambda job: (job.submit_ms, job.job_id))
        if at_cut[spec.job_id].state is not JobState.DONE
    ]
    intervals = sum(len(job.intervals) for job in jobs)
    if any(capacity < 0 for _, _, capacity in caps):
        return BoundResult(
            unit, SCALE, fifo_starts, "INFEASIBLE", None, None, (), len(jobs), intervals,
            perf_counter_ns() - started, resume_rule, 0, admission_rule,
        )  # fmt: skip

    tenants = sorted((tenant.tenant for tenant in inputs.tenants), key=lambda name: name.encode())
    for tenant in tenants:
        members = [job for job in jobs if job.spec.tenant == tenant]
        used = [interval for job in members for interval in job.intervals]
        demands = [job.spec.gpus for job in members for _ in job.intervals]
        slack = sum(job.spec.gpus for job in members)
        if not used:
            continue
        if horizon > 0:
            used.append(model.new_fixed_size_interval_var(0, horizon, f"gpu-{tenant}"))
            demands.append(slack)
        model.add_cumulative(used, demands, capacity_by_tenant.get(tenant, 0) + slack)
    if caps and jobs:
        used = [interval for job in jobs for interval in job.intervals]
        demands = [
            job.spec.gpus * gpu_draw(_active_w(inputs, job.spec))
            for job in jobs
            for _ in job.intervals
        ]
        ceiling = sum(demands) + max(capacity for _, _, capacity in caps)
        for index, (first, last, capacity) in enumerate(caps):
            used.append(model.new_fixed_size_interval_var(first, last - first, f"cap{index}"))
            demands.append(ceiling - capacity)
        model.add_cumulative(used, demands, ceiling)
    if fifo_starts:
        for tenant in tenants:
            queue = [job for job in jobs if job.spec.tenant == tenant and not job.started]
            for ahead, behind in zip(queue, queue[1:], strict=False):
                model.add(ahead.starts[0] <= behind.starts[0])
    rules = _resume_rules(model, inputs, jobs, unit, resume_checks_ms) if resume_rule else 0

    ref = {observation.job_id: observation for observation in reference}
    if not exposure <= {job.spec.job_id for job in jobs}:
        raise ValueError("An exposure job finished before the first notice")
    values: list[cp_model.LinearExprT] = []
    ranges: list[tuple[int, int]] = []
    for tenant in tenants:
        members = [job for job in jobs if job.spec.tenant == tenant and job.spec.job_id in exposure]
        if not members:
            values.append(0)
            ranges.append((0, 0))
            continue
        constant = Fraction(0)
        terms: list[cp_model.LinearExprT] = []
        top = 0
        for job in members:
            runtime = max(isolated_runtime_ms(job.spec), tau_ms) * len(members)
            reference_ms = _completion_ms(job.spec, ref[job.spec.job_id], inputs.horizon_ms)
            floor_sub = SUBUNITS * (job.earliest_ms - unit * job.base) // unit
            span = max(SUBUNITS * (job.upper - job.base), floor_sub)
            late = model.new_int_var(floor_sub, span, f"m{job.spec.job_id}")
            model.add(late >= SUBUNITS * (job.completion - job.base))
            constant += Fraction(unit * job.base - reference_ms, runtime)
            coefficient = SCALE * unit // (SUBUNITS * runtime)
            terms.append(coefficient * late)
            top += coefficient * span
        offset = math.floor(SCALE * constant)
        values.append(sum(terms) + offset)
        ranges.append((offset, offset + top))
    worst = model.new_int_var(min(low for low, _ in ranges), max(high for _, high in ranges), "z")
    for value in values:
        model.add(worst >= value)

    solver = cp_model.CpSolver()
    solver.parameters.random_seed = settings.seed
    solver.parameters.num_workers = settings.workers
    solver.parameters.interleave_search = True
    solver.parameters.max_deterministic_time = settings.deterministic_time
    solver.parameters.max_time_in_seconds = settings.wall_time_s
    solver.parameters.max_memory_in_mb = settings.memory_mb

    def solve(stage: int, objective: cp_model.LinearExprT) -> StageResult:
        model.minimize(objective)
        status = _STATUS.get(solver.solve(model), "UNKNOWN")
        found = status in ("OPTIMAL", "FEASIBLE")
        if status in ("OPTIMAL", "INFEASIBLE", "MODEL_INVALID"):
            stopped = ""
        elif solver.wall_time >= settings.wall_time_s:
            stopped = "wall time"
        elif solver.deterministic_time >= settings.deterministic_time:
            stopped = "deterministic time"
        else:
            stopped = "memory"
        return StageResult(
            stage,
            status,
            round(solver.objective_value) if found else None,
            math.ceil(solver.best_objective_bound - 1e-6) if found else None,
            solver.deterministic_time,
            solver.wall_time,
            status != "OPTIMAL" and solver.wall_time >= settings.wall_time_s,
            stopped,
        )

    first = solve(1, worst)
    stages = [first]
    relaxed: TenantValues | None = None
    if first.objective is not None:
        relaxed = tuple(
            (tenant, _relaxed(inputs, jobs, ref, exposure, tenant, solver, unit, tau_ms))
            for tenant in tenants
        )
        if settings.lexicographic and len(values) > 1:
            model.add(worst <= first.objective)
            stages.append(solve(2, sum(values)))
    bound = Fraction(first.bound, SCALE) if first.bound is not None else None
    return BoundResult(
        unit,
        SCALE,
        fifo_starts,
        first.status,
        bound,
        relaxed,
        tuple(stages),
        len(jobs),
        intervals,
        perf_counter_ns() - started,
        resume_rule,
        rules,
        admission_rule,
    )


def _relaxed(
    inputs: EngineInputs,
    jobs: Sequence[_Job],
    ref: dict[int, JobObservation],
    exposure: frozenset[int],
    tenant: str,
    solver: cp_model.CpSolver,
    unit: int,
    tau_ms: int,
) -> Fraction:
    members = [job for job in jobs if job.spec.tenant == tenant and job.spec.job_id in exposure]
    if not members:
        return Fraction(0)
    total = Fraction(0)
    for job in members:
        spec = job.spec
        reference_ms = _completion_ms(spec, ref[spec.job_id], inputs.horizon_ms)
        total += Fraction(
            unit * solver.value(job.completion) - reference_ms,
            max(isolated_runtime_ms(spec), tau_ms),
        )
    return total / len(members)


def placement_threshold(gpus: int, nodes: int, width: int) -> int:
    """GPUs other jobs may occupy or reserve on ``nodes`` nodes of ``width`` GPUs while a
    best-fit placement of ``gpus`` must still exist (negative: never guaranteed).

    Up to ``width`` GPUs, all nodes fail only if each holds more than ``width - gpus``, which
    takes ``nodes * (width - gpus + 1)`` GPUs. A wider gang needs ``gpus // width`` untouched
    nodes and, with a remainder, one more; each occupied GPU touches at most one node.
    """
    if gpus <= width:
        return nodes * (width - gpus + 1) - 1
    return nodes - gpus // width - (1 if gpus % width else 0)


def _resume_rules(
    model: cp_model.CpModel,
    inputs: EngineInputs,
    jobs: Sequence[_Job],
    unit: int,
    checks_ms: Sequence[int],
) -> int:
    """Impose rules (A) and (B) of the module docstring; return how many were added."""
    wake_ms = inputs.power.wake_ms
    wake = -(-wake_ms // unit)
    events = sorted(inputs.events, key=lambda event: (event.notice_ms, event.event_id))
    tenants = sorted({job.spec.tenant for job in jobs}, key=lambda name: name.encode())
    added = 0
    for index, event in enumerate(events):
        next_ms = events[index + 1].notice_ms if index + 1 < len(events) else inputs.horizon_ms
        next_ms = min(next_ms, inputs.horizon_ms)
        eligible_ms = event.end_ms + inputs.resume_ramp_ms
        for tenant in tenants:
            widths = {node.gpu_count for node in inputs.nodes if node.tenant == tenant}
            count = sum(1 for node in inputs.nodes if node.tenant == tenant)
            group = [job for job in jobs if job.spec.tenant == tenant]
            paused = [job for job in group if event.event_id in job.boundaries]
            if not paused or len(widths) != 1:
                continue
            width = widths.pop()
            name = f"e{event.event_id}{tenant}"
            for offset in checks_ms:
                check = -(-(eligible_ms + offset) // unit)
                movers = [
                    job
                    for job in paused
                    if check * unit + wake_ms + job.spec.restore_ms < next_ms
                    and placement_threshold(job.spec.gpus, count, width) >= 0
                ]
                if not movers:
                    continue
                held: list[cp_model.LinearExprT] = []
                for other in group:
                    begun = model.new_bool_var(f"{name}a{check}_{other.spec.job_id}")
                    model.add(other.starts[0] <= check + wake + 1).only_enforce_if(begun)
                    model.add(other.starts[0] >= check + wake + 2).only_enforce_if(~begun)
                    alive = model.new_bool_var(f"{name}b{check}_{other.spec.job_id}")
                    model.add(other.completion >= check - 1).only_enforce_if(alive)
                    model.add(other.completion <= check - 2).only_enforce_if(~alive)
                    holds = model.new_bool_var(f"{name}c{check}_{other.spec.job_id}")
                    model.add_bool_and([begun, alive]).only_enforce_if(holds)
                    model.add_bool_or([~begun, ~alive]).only_enforce_if(~holds)
                    held.append(other.spec.gpus * holds)
                occupied = sum(held)
                light: dict[int, cp_model.IntVar] = {}
                for job in movers:
                    gpus = job.spec.gpus
                    if gpus not in light:
                        limit = placement_threshold(gpus, count, width) + gpus
                        light[gpus] = model.new_bool_var(f"{name}l{check}_{gpus}")
                        model.add(occupied <= limit).only_enforce_if(light[gpus])
                        model.add(occupied >= limit + 1).only_enforce_if(~light[gpus])
                    pause, restart = job.boundaries[event.event_id]
                    deadline = check + (wake_ms + job.spec.restore_ms) // unit
                    model.add(restart <= deadline).only_enforce_if([pause, light[gpus]])
                    added += 1
            longest = max(job.spec.restore_ms for job in paused)
            first = -(-(eligible_ms + wake_ms) // unit)
            last = (next_ms - wake_ms - longest) // unit - 1
            if last < first:
                continue
            for fresh in group:
                if fresh.started:
                    continue
                late = model.new_bool_var(f"{name}f_{fresh.spec.job_id}")
                after = model.new_bool_var(f"{name}g_{fresh.spec.job_id}")
                before = model.new_bool_var(f"{name}h_{fresh.spec.job_id}")
                start = fresh.starts[0]
                model.add(start >= first).only_enforce_if(after)
                model.add(start <= first - 1).only_enforce_if(~after)
                model.add(start <= last).only_enforce_if(before)
                model.add(start >= last + 1).only_enforce_if(~before)
                model.add_bool_and([after, before]).only_enforce_if(late)
                model.add_bool_or([~after, ~before]).only_enforce_if(~late)
                for job in paused:
                    if job is fresh or job.spec.gpus > fresh.spec.gpus:
                        continue
                    pause, restart = job.boundaries[event.event_id]
                    slack = (wake_ms + job.spec.restore_ms) // unit + 1
                    model.add(restart <= start + slack).only_enforce_if([pause, late])
                    added += 1
    return added
