"""Statistical validation of the simulator and the attribution, with a Markdown report.

Sections (the exact tests live under tests/validation):

1. An independent dispatcher (tests/validation/dispatcher.py) reproduces the engine's
   zero-event starts and finishes on the two-day sample and the full window.
2. Common random numbers: within-seed correlation of the policies' M1 and M2 across the
   sample matrix, and Var(d) against Var(A) + Var(B) for every policy pair.
3. Random victim against the other policies: per policy, the share of seeds in which it
   does better, equally or worse than the random-victim floor on M1 and M2.
4. Input shaking: +-1 to 5 min on 10 percent of new arrivals, one shake per seed.
5. Arrival feedback: a user's next submission, when it followed the previous job's
   completion, is delayed by that job's extra delay, and the user's later jobs move with it;
   the shifts are iterated with damping 0.5 (each round moves halfway to the shifts the
   previous round's delays imply) for up to 10 rounds, and convergence is reported.
6. Sensitivity of the policy ranking (Kendall tau-b) to tau, signal-checkpoint stall,
   restore, host power and bare idle draw; power variants recalibrate their targets.
7. Hold linearity anomalies on the sample (exact test 13, counted on real windows).

Runs use the sample matrix's base configuration and calendars; M1 and M2 come from the
ungated attributed delay (Ddir + R + I summed over events), so they need no placebos.
``--dispatch easy`` runs every section with EASY backfill (``engine.dispatch: easy``) and
user-history scheduler estimates, which need each slice's ``.scheduler.csv`` history file;
the independent dispatcher replays the same rule. ``--deferred-backfill`` sets
``engine.deferred_backfill`` in every EASY configuration: ``blocked`` (the default) stops a
tenant's backfill while its head is deferred, ``reserved`` backfills around it. FIFO accepts
only ``blocked``. Zero-event runs have no deferred heads, so the dispatcher check is the same
under both.
"""

import argparse
import csv
import json
import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from fractions import Fraction
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from fairdr.config import RunConfig, load_config
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.metrics.attribution import projected_completion
from fairdr.metrics.core import global_delay, run_metrics
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobState, Perturbation, TransitionKind
from fairdr.rng import DrawKey, uniform_int
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.api import FIRST_NEW_ARRIVAL_MS
from fairdr.workload.events import reference_power_at
from tests.validation.dispatcher import DISPATCH, replay

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "interim" / "sample-matrix" / "sweep.json"
EVENTS = ROOT / "data" / "interim" / "events_venus_top5_2day.csv"
MATRIX = ROOT / "data" / "interim" / "sample-matrix" / "analysis" / "runs.csv"
FULL = ROOT / "configs" / "scenarios" / "venus_full_all15.yaml"
OUT = ROOT / "data" / "results" / "validation"

POLICIES = (
    "fairdr",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
    "astraea-style",
    "fixed-priority",
    "round-robin-burden",
    "equal-cap",
    "random-victim",
    "themis-style",
    "hypp-no-memory",
    "hypp-daily-reset",
    "hypp-decayed",
    "horizon-planner",
    "horizon-planner-no-forecast",
    "least-debt-first",
    "water-filling",
)
"""Every policy ``build_policy`` constructs except the opt-in admission-aware FairDR."""
FLOOR = "random-victim"
DEFERRED_BACKFILL = ("blocked", "reserved")
TAUS_MS = (5_000, 10_000, 60_000)
BASE_TAU_MS = 10_000
DEPTH_PERMILLE = 250
MINUTE = 60_000


# ------------------------------------------------------------------------------- inputs


def engine_settings(dispatch: str, deferred_backfill: str = "blocked") -> dict[str, str]:
    """The engine's dispatcher and deferred-head rule. The rule acts only under EASY; FIFO
    accepts only the default ``blocked``, as the engine configuration does."""
    if dispatch not in DISPATCH:
        raise ValueError(f"Unknown dispatch {dispatch!r}")
    if deferred_backfill not in DEFERRED_BACKFILL:
        raise ValueError(f"Unknown deferred backfill {deferred_backfill!r}")
    if dispatch != "easy" and deferred_backfill != "blocked":
        raise ValueError(f"deferred_backfill {deferred_backfill!r} needs dispatch 'easy'")
    return {"dispatch": dispatch, "deferred_backfill": deferred_backfill}


def with_dispatch(
    config: RunConfig, dispatch: str, deferred_backfill: str = "blocked"
) -> RunConfig:
    """The run under the dispatcher being checked, whatever the scenario configures."""
    raw = config.model_dump()
    raw["engine"] = {**raw["engine"], **engine_settings(dispatch, deferred_backfill)}
    return RunConfig.model_validate(raw)


def sample_config(
    seed: int,
    policy: str,
    overrides: dict[str, dict[str, Any]],
    dispatch: str = "fifo",
    deferred_backfill: str = "blocked",
) -> RunConfig:
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))["base"]
    raw["root_seed"] = seed
    raw["policy"] = {**raw["policy"], "name": policy}
    raw["engine"] = {**raw.get("engine", {}), **engine_settings(dispatch, deferred_backfill)}
    for section, values in overrides.items():
        raw[section] = {**raw[section], **values}
    return RunConfig.model_validate(raw)


def calendar(seed: int) -> tuple[CurtailmentEvent, ...]:
    with EVENTS.open(encoding="utf-8", newline="") as stream:
        return tuple(
            CurtailmentEvent(
                *(int(row[k]) for k in ("event_id", "notice_ms", "start_ms", "end_ms", "target_w"))
            )
            for row in csv.DictReader(stream)
            if int(row["seed"]) == seed
        )


def load_jobs(config: RunConfig) -> tuple[JobSpec, ...]:
    return HeliosSliceAdapter.for_config(config).load(
        ROOT / config.workload_path, root_seed=config.root_seed
    )


def shake(jobs: Sequence[JobSpec], seed: int, horizon_ms: int) -> tuple[JobSpec, ...]:
    """Move 10 percent of new arrivals by 1 to 5 whole minutes either way (keyed draws)."""
    shaken = []
    for job in jobs:
        key = DrawKey(seed, "validation.shake", f"job:{job.job_id}")
        if job.submit_ms >= FIRST_NEW_ARRIVAL_MS and uniform_int(key, 0, 9) == 0:
            minutes = uniform_int(replace(key, draw_index=1), 1, 5)
            sign = 1 if uniform_int(replace(key, draw_index=2), 0, 1) else -1
            moved = job.submit_ms + sign * minutes * MINUTE
            job = replace(job, submit_ms=min(max(moved, FIRST_NEW_ARRIVAL_MS), horizon_ms - 1))
        shaken.append(job)
    return tuple(shaken)


def feedback_shifts(
    jobs: Sequence[JobSpec], delay_ms: dict[int, int], finish_ms: dict[int, int | None]
) -> dict[int, int]:
    """Per job, how much later its user submits it under arrival feedback.

    A user's new arrival that followed the previous job's reference finish (the user waited
    for it) moves by that job's extra delay, and every later job of the user moves with it:
    ``s_{k+1} = s_k + max(0, d_k)``. ``finish_ms`` is the unshifted reference; ``delay_ms``
    the extra delays of the run being fed back.
    """
    by_user: dict[str, list[JobSpec]] = {}
    for job in sorted(jobs, key=lambda job: (job.submit_ms, job.job_id)):
        by_user.setdefault(job.user, []).append(job)
    shifts: dict[int, int] = {}
    for user_jobs in by_user.values():
        shift = 0
        previous: JobSpec | None = None
        for job in user_jobs:
            if job.submit_ms >= FIRST_NEW_ARRIVAL_MS and previous is not None:
                done = finish_ms.get(previous.job_id)
                if done is not None and job.submit_ms >= done:
                    shift += max(0, delay_ms.get(previous.job_id, 0))
            if shift:
                shifts[job.job_id] = shift
            previous = job
    return shifts


def reference_draws(
    events: Sequence[CurtailmentEvent], reference: engine.Sim, inputs: EngineInputs
) -> dict[int, int]:
    """Each event's zero-event reference draw at its start: the horizon planner's load
    forecast."""
    power = inputs.power
    initial = sum(power.host_w + node.gpu_count * power.bare_idle_w for node in inputs.nodes)
    transitions = engine.records(reference).transitions
    return {e.event_id: reference_power_at(transitions, e.start_ms, initial) for e in events}


def recalibrated(
    events: Sequence[CurtailmentEvent], reference: engine.Sim, inputs: EngineInputs
) -> tuple[CurtailmentEvent, ...]:
    """Targets 25 percent below the reference draw just before each start."""
    power = inputs.power
    initial = sum(power.host_w + node.gpu_count * power.bare_idle_w for node in inputs.nodes)
    transitions = engine.records(reference).transitions
    return tuple(
        replace(
            e,
            target_w=reference_power_at(transitions, e.start_ms, initial)
            * (1000 - DEPTH_PERMILLE)
            // 1000,
        )
        for e in events
    )


# ---------------------------------------------------------------------------------- runs


@dataclass(frozen=True, slots=True)
class Task:
    section: str
    variant: str
    seed: int
    policy: str
    overrides: dict[str, dict[str, Any]] = field(default_factory=dict)
    recalibrate: bool = False
    shake: bool = False
    shifts: dict[int, int] = field(default_factory=dict)  # arrival feedback, by job ID
    dispatch: str = "fifo"
    deferred_backfill: str = "blocked"


@dataclass(frozen=True, slots=True)
class Outcome:
    section: str
    variant: str
    seed: int
    policy: str
    m1: dict[int, str]  # by tau
    m2: dict[int, str]
    worst: str
    valid: bool
    seconds: float
    delays: dict[int, int]
    finishes: dict[int, int | None]


def evaluate(task: Task) -> Outcome:
    started = time.perf_counter()
    config = sample_config(
        task.seed, task.policy, task.overrides, task.dispatch, task.deferred_backfill
    )
    jobs = load_jobs(config)
    if task.shake:
        jobs = shake(jobs, task.seed, config.horizon_ms)
    if task.shifts:
        last = config.horizon_ms - 1
        jobs = tuple(
            replace(job, submit_ms=min(job.submit_ms + task.shifts.get(job.job_id, 0), last))
            for job in jobs
        )
    events = calendar(task.seed)
    quiet = build_engine_inputs(config, jobs, ())
    reference = engine.run_until(
        engine.create_sim(quiet, build_policy(config, quiet.tenants, task.seed, quiet.events)),
        quiet.horizon_ms,
    )
    if task.recalibrate:
        events = recalibrated(events, reference, quiet)
    inputs = build_engine_inputs(config, jobs, events)
    draws = reference_draws(inputs.events, reference, quiet)
    result = run_attribution(
        inputs, build_policy(config, inputs.tenants, task.seed, inputs.events, draws)
    )
    delays: dict[int, int] = {}
    for row in result.attributions:
        delays[row.job_id] = (
            delays.get(row.job_id, 0) + row.direct_ms + row.residual_ms + row.indirect_ms
        )
    observed = engine.observe_jobs(reference)
    m1: dict[int, str] = {}
    m2: dict[int, str] = {}
    worst = ""
    for tau in TAUS_MS:
        metrics = run_metrics(
            inputs.jobs,
            inputs.tenants,
            inputs.events,
            inputs.horizon_ms,
            observed,
            result.records,
            result.observations,
            tau_ms=tau,
            attributed_delay_ms=delays,
        )
        m1[tau], m2[tau] = str(metrics.worst_slowdown), str(metrics.mean_slowdown)
        if tau == BASE_TAU_MS:
            worst = metrics.worst_tenant
    extra = global_delay(observed, result.observations, inputs.horizon_ms)
    return Outcome(
        task.section,
        task.variant,
        task.seed,
        task.policy,
        m1,
        m2,
        worst,
        not result.records.violations,
        time.perf_counter() - started,
        extra,
        {o.job_id: o.finish_ms for o in observed},
    )


# --------------------------------------------------------------------------- statistics


def kendall_tau_b(x: Sequence[Fraction], y: Sequence[Fraction]) -> float:
    concordant = discordant = ties_x = ties_y = 0
    for i, k in combinations(range(len(x)), 2):
        dx, dy = x[i] - x[k], y[i] - y[k]
        if dx == 0 and dy == 0:
            continue
        if dx == 0:
            ties_x += 1
        elif dy == 0:
            ties_y += 1
        elif (dx > 0) == (dy > 0):
            concordant += 1
        else:
            discordant += 1
    denominator = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denominator if denominator else math.nan


def mean_fraction(values: Sequence[Fraction]) -> Fraction:
    return sum(values, Fraction(0)) / len(values)


def ranking(outcomes: Sequence[Outcome], metric: str, tau: int) -> dict[str, Fraction]:
    """Mean of the metric over seeds, per policy (lower is better)."""
    means = {}
    for name in POLICIES:
        values = [Fraction(getattr(o, metric)[tau]) for o in outcomes if o.policy == name]
        if values:
            means[name] = mean_fraction(values)
    return means


def order(means: dict[str, Fraction]) -> list[str]:
    return sorted(means, key=lambda name: (means[name], name))


def signs(outcomes: Sequence[Outcome], metric: str, tau: int) -> dict[tuple[str, int], int]:
    """Sign of FairDR minus each baseline, per (baseline, seed)."""
    value = {(o.policy, o.seed): Fraction(getattr(o, metric)[tau]) for o in outcomes}
    result = {}
    for (name, seed), baseline in value.items():
        if name != "fairdr" and ("fairdr", seed) in value:
            difference = value[("fairdr", seed)] - baseline
            result[(name, seed)] = (difference > 0) - (difference < 0)
    return result


def random_victim(outcomes: Sequence[Outcome]) -> list[dict[str, Any]]:
    """Each policy against the random-victim floor, seed by seed, at tau = 10 s."""
    value = {
        (metric, o.policy, o.seed): Fraction(getattr(o, metric)[BASE_TAU_MS])
        for o in outcomes
        for metric in ("m1", "m2")
    }
    seeds = sorted({o.seed for o in outcomes if o.policy == FLOOR})
    rows = []
    for name in POLICIES:
        if name == FLOOR:
            continue
        row: dict[str, Any] = {"policy": name}
        for metric in ("m1", "m2"):
            shared = [s for s in seeds if (metric, name, s) in value]
            gaps = [value[(metric, name, s)] - value[(metric, FLOOR, s)] for s in shared]
            row[f"{metric}_better"] = sum(gap < 0 for gap in gaps)
            row[f"{metric}_equal"] = sum(gap == 0 for gap in gaps)
            row[f"{metric}_worse"] = sum(gap > 0 for gap in gaps)
            row[f"{metric}_mean_gap"] = float(mean_fraction(gaps)) if gaps else math.nan
        rows.append(row)
    return rows


def crn(matrix: Path) -> list[dict[str, Any]]:
    """Common random numbers on the sample matrix's gated M1 and M2 (FIFO, 30 seeds)."""
    rows = list(csv.DictReader(matrix.open(encoding="utf-8", newline="")))
    return crn_table(
        {
            metric: {(r["policy"], int(r["seed"])): float(Fraction(r[metric])) for r in rows}
            for metric in ("M1", "M2")
        }
    )


def crn_outcomes(outcomes: Sequence[Outcome]) -> list[dict[str, Any]]:
    """The same on this run's own base outcomes (ungated, at tau = 10 s)."""
    return crn_table(
        {
            label: {
                (o.policy, o.seed): float(Fraction(getattr(o, metric)[BASE_TAU_MS]))
                for o in outcomes
            }
            for label, metric in (("M1", "m1"), ("M2", "m2"))
        }
    )


def crn_table(values: dict[str, dict[tuple[str, int], float]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for metric, value in values.items():
        seeds = sorted({seed for _, seed in value})
        if len(seeds) < 2:
            continue  # a variance needs two seeds
        for a, b in combinations(POLICIES, 2):
            if not all((p, s) in value for p in (a, b) for s in seeds):
                continue
            xa = [value[(a, s)] for s in seeds]
            xb = [value[(b, s)] for s in seeds]
            d = [x - y for x, y in zip(xa, xb, strict=True)]
            var_a, var_b, var_d = (statistics.variance(v) for v in (xa, xb, d))
            table.append(
                {
                    "metric": metric,
                    "a": a,
                    "b": b,
                    "seeds": len(seeds),
                    "correlation": statistics.correlation(xa, xb) if var_a and var_b else math.nan,
                    "var_d": var_d,
                    "var_a_plus_var_b": var_a + var_b,
                    "ratio": var_d / (var_a + var_b) if var_a + var_b else math.nan,
                }
            )
    return table


# -------------------------------------------------------------------------- dispatcher


def dispatcher_check(dispatch: str, deferred_backfill: str = "blocked") -> list[dict[str, Any]]:
    rows = []
    for label, config in (
        ("sample", sample_config(0, "throughput-greedy", {}, dispatch, deferred_backfill)),
        ("full window", with_dispatch(load_config(FULL), dispatch, deferred_backfill)),
    ):
        started = time.perf_counter()
        jobs = load_jobs(config)
        inputs = build_engine_inputs(config, jobs, ())
        sim = engine.run_until(
            engine.create_sim(inputs, build_policy(config, inputs.tenants, 0, inputs.events)),
            inputs.horizon_ms,
        )
        engine_s = time.perf_counter() - started
        observed = {o.job_id: o for o in engine.observe_jobs(sim)}
        started = time.perf_counter()
        mine = replay(
            inputs.jobs, inputs.tenants, inputs.nodes, inputs.horizon_ms, dispatch=dispatch
        )
        rows.append(
            {
                "trace": label,
                "jobs": len(jobs),
                "start_mismatches": sum(
                    mine.start_ms[j] != observed[j].first_start_ms for j in observed
                ),
                "finish_mismatches": sum(
                    mine.finish_ms[j] != observed[j].finish_ms for j in observed
                ),
                "unfinished_at_horizon": sum(observed[j].finish_ms is None for j in observed),
                "engine_seconds": round(engine_s, 1),
                "dispatcher_seconds": round(time.perf_counter() - started, 1),
            }
        )
    return rows


# ------------------------------------------------------------------------ hold anomalies


def _changes(branch: engine.Sim, prefix: int) -> list[tuple[object, ...]]:
    """The branch's changes after the fork, in log order, without hold records."""
    return [
        (r.kind, r.job_id, r.reason, r.state_after)
        for r in engine.records(branch).transitions[prefix:]
        if r.kind is not TransitionKind.HOLD
    ]


def _completions(branch: engine.Sim, specs: dict[int, JobSpec], end: int) -> dict[int, int]:
    seen = {o.job_id: o for o in engine.observe_jobs(branch)}
    return {
        j: projected_completion(specs[j], seen[j], end) for j in specs if specs[j].submit_ms < end
    }


def hold_anomalies(
    seed: int,
    policy: str,
    holds: Sequence[int],
    dispatch: str = "fifo",
    deferred_backfill: str = "blocked",
) -> dict[str, Any]:
    """Exact test 13 on the sample: for every job running at each event's notice, the
    unheld, h and 2h counterfactual forks; linear when their change order matches."""
    config = sample_config(seed, policy, {}, dispatch, deferred_backfill)
    jobs = load_jobs(config)
    inputs = build_engine_inputs(config, jobs, calendar(seed))
    specs = {job.job_id: job for job in inputs.jobs}
    counts = {
        "pairs": 0,
        "order_changed": 0,
        "linear_when_unchanged": 0,
        "nonlinear": 0,
        "bound_violations_order_changed": 0,
        "bound_violations_order_unchanged": 0,
    }
    sim = engine.create_sim(inputs, build_policy(config, inputs.tenants, seed, inputs.events))
    ordered = sorted(inputs.events, key=lambda e: e.notice_ms)
    for index, event in enumerate(ordered):
        end = min(
            event.end_ms + 12 * 60 * MINUTE,
            ordered[index + 1].notice_ms if index + 1 < len(ordered) else inputs.horizon_ms,
        )
        engine.run_until(sim, event.notice_ms)
        snap = engine.snapshot(sim)
        prefix = len(engine.records(sim).transitions)
        at_cut = {o.job_id: o for o in engine.observe_jobs(sim)}
        base = engine.run_until(engine.fork(snap, drop_event=event.event_id), end)

        base_order, base_done = _changes(base, prefix), _completions(base, specs, end)
        running = [
            j
            for j, o in at_cut.items()
            if o.state is JobState.RUNNING and o.progress_ms < specs[j].service_ms
        ]
        for held in running:
            tenant = specs[held].tenant
            members = [j for j in base_done if specs[j].tenant == tenant]
            exposed = sum(
                specs[j].gpus
                for j in members
                if specs[j].submit_ms >= event.notice_ms or at_cut[j].finish_ms is None
            )
            for hold in holds:
                stats = []
                orders = []
                for length in (hold, 2 * hold):
                    branch = engine.run_until(
                        engine.fork(
                            snap,
                            drop_event=event.event_id,
                            perturb=Perturbation((held,), length, "execution_hold"),
                        ),
                        end,
                    )
                    done = _completions(branch, specs, end)
                    stats.append(
                        sum(specs[j].gpus * (done[j] - base_done[j]) for j in members)
                        - specs[held].gpus * length
                    )
                    orders.append(_changes(branch, prefix))
                counts["pairs"] += 1
                unchanged = base_order == orders[0] == orders[1]
                if not unchanged:
                    counts["order_changed"] += 1
                elif stats[1] == 2 * stats[0]:
                    counts["linear_when_unchanged"] += 1
                else:
                    counts["nonlinear"] += 1
                if abs(stats[0]) > hold * exposed:
                    label = "unchanged" if unchanged else "changed"
                    counts[f"bound_violations_order_{label}"] += 1
    return {"seed": seed, "policy": policy, "holds_ms": list(holds), **counts}


# ------------------------------------------------------------------------------ report


SENSITIVITY: dict[str, tuple[dict[str, dict[str, Any]], bool]] = {
    "stall 0 s": ({"checkpoint": {"stall_ms": 0}}, False),
    "stall 60 s": ({"checkpoint": {"stall_ms": 60_000}}, False),
    "restore 20/30 s": (
        {"checkpoint": {"restore_small_ms": 20_000, "restore_large_ms": 30_000}},
        False,
    ),
    "restore 120/180 s": (
        {"checkpoint": {"restore_small_ms": 120_000, "restore_large_ms": 180_000}},
        False,
    ),
    "host 900 W": ({"power": {"host_w": 900}}, True),
    "bare idle 22 W": ({"power": {"bare_idle_w": 22}}, True),
    "bare idle 40 W": ({"power": {"bare_idle_w": 40}}, True),
}


def run_tasks(tasks: Sequence[Task], workers: int, log: Callable[[str], None]) -> list[Outcome]:
    log(f"{len(tasks)} runs on {workers} workers")
    with Pool(workers) as pool:
        return list(pool.imap(evaluate, tasks, chunksize=1))


def compare(
    label: str, base: Sequence[Outcome], other: Sequence[Outcome], tau: int = BASE_TAU_MS
) -> dict[str, Any]:
    """Rank and sign stability of ``other`` (scored at ``tau``) against the base runs
    scored at the base tau."""
    row: dict[str, Any] = {"variant": label}
    for metric in ("m1", "m2"):
        before, after = ranking(base, metric, BASE_TAU_MS), ranking(other, metric, tau)
        names = [n for n in POLICIES if n in before and n in after]
        row[f"{metric}_tau_b"] = kendall_tau_b(
            [before[n] for n in names], [after[n] for n in names]
        )
        row[f"{metric}_order"] = order(after)
        s0, s1 = signs(base, metric, BASE_TAU_MS), signs(other, metric, tau)
        shared = [k for k in s0 if k in s1]
        row[f"{metric}_sign_agreement"] = (
            sum(s0[k] == s1[k] for k in shared) / len(shared) if shared else math.nan
        )
    row["invalid_runs"] = sum(not o.valid for o in other)
    return row


def arrival_feedback(
    base: Sequence[Outcome],
    workers: int,
    log: Callable[[str], None],
    dispatch: str,
    deferred_backfill: str = "blocked",
    rounds: int = 10,
) -> tuple[list[Outcome], list[dict[str, Any]]]:
    """Damped arrival feedback: each round moves every shift halfway (rounded half to even)
    toward the shifts that the previous round's extra delays imply, then reruns; it stops
    when no shift changes or after ``rounds`` rounds."""
    jobs = {
        seed: load_jobs(sample_config(seed, POLICIES[0], {}, dispatch, deferred_backfill))
        for seed in {o.seed for o in base}
    }
    finishes = {(o.policy, o.seed): o.finishes for o in base}
    delays = {(o.policy, o.seed): o.delays for o in base}
    shifts: dict[tuple[str, int], dict[int, int]] = {key: {} for key in finishes}
    history: list[dict[str, Any]] = []
    outcomes: list[Outcome] = []
    for round_index in range(1, rounds + 1):
        new: dict[tuple[str, int], dict[int, int]] = {}
        steps: list[int] = []
        for key in finishes:
            target = feedback_shifts(jobs[key[1]], delays[key], finishes[key])
            old = shifts[key]
            moved: dict[int, int] = {}
            for job_id in set(target) | set(old):
                before = old.get(job_id, 0)
                after = before + round(Fraction(target.get(job_id, 0) - before, 2))
                steps.append(abs(after - before))
                if after:
                    moved[job_id] = after
            new[key] = moved
        changed = sum(new[key] != shifts[key] for key in new)
        values = [value for values in new.values() for value in values.values()]
        history.append(
            {
                "round": round_index,
                "runs_with_changed_shifts": changed,
                "max_step_h": max(steps, default=0) / 3_600_000,
                "shifted_jobs_per_run": len(values) / len(new),
                "median_shift_h": statistics.median(values) / 3_600_000 if values else 0.0,
                "max_shift_h": max(values, default=0) / 3_600_000,
            }
        )
        if changed == 0:
            break
        shifts = new
        outcomes = run_tasks(
            [
                Task(
                    "feedback",
                    "arrival feedback",
                    seed,
                    name,
                    shifts=shifts[(name, seed)],
                    dispatch=dispatch,
                    deferred_backfill=deferred_backfill,
                )
                for name, seed in shifts
            ],
            workers,
            log,
        )
        delays = {(o.policy, o.seed): o.delays for o in outcomes}
    history[-1]["converged"] = history[-1]["runs_with_changed_shifts"] == 0
    return outcomes, history


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dispatch", choices=DISPATCH, default="fifo")
    parser.add_argument(
        "--deferred-backfill",
        choices=DEFERRED_BACKFILL,
        default="blocked",
        help="engine.deferred_backfill for every EASY configuration (FIFO takes blocked)",
    )
    parser.add_argument("--seeds", type=int, default=5, help="Seeds 0..n-1 for sections 4-6")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--skip", nargs="*", default=(), help="Sections to skip (1-7)")
    args = parser.parse_args(argv)
    if args.dispatch != "easy" and args.deferred_backfill != "blocked":
        parser.error("--deferred-backfill reserved needs --dispatch easy")
    return args


def main() -> None:
    args = parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    deferred = args.deferred_backfill
    report: dict[str, Any] = {
        "dispatch": args.dispatch,
        "deferred_backfill": deferred,
        "seeds": list(range(args.seeds)),
    }

    def log(message: str) -> None:
        print(f"[{time.perf_counter() - started:7.1f} s] {message}", flush=True)

    if "1" not in args.skip:
        log("1. independent dispatcher")
        report["dispatcher"] = dispatcher_check(args.dispatch, deferred)
    if "2" not in args.skip:
        log("2. common random numbers")
        report["crn"] = crn(MATRIX)
    seeds = range(args.seeds)
    dispatch = args.dispatch
    base_tasks = [
        Task("base", "base", s, p, dispatch=dispatch, deferred_backfill=deferred)
        for s in seeds
        for p in POLICIES
    ]
    log("base runs")
    base = run_tasks(base_tasks, args.workers, log)
    report["base"] = [
        {k: v for k, v in asdict(o).items() if k not in ("delays", "finishes")} for o in base
    ]
    report["crn_own_runs"] = crn_outcomes(base)
    if "3" not in args.skip:
        log("3. random victim")
        report["random_victim"] = random_victim(base)
    comparisons = []
    for tau in TAUS_MS:
        if tau != BASE_TAU_MS:
            comparisons.append(compare(f"tau {tau // 1000} s", base, base, tau))
    tasks: list[Task] = []
    if "4" not in args.skip:
        tasks += [
            Task(
                "shake",
                "shaken arrivals",
                s,
                p,
                shake=True,
                dispatch=dispatch,
                deferred_backfill=deferred,
            )
            for s in seeds
            for p in POLICIES
        ]
    if "6" not in args.skip:
        for label, (overrides, recalibrate) in SENSITIVITY.items():
            tasks += [
                Task(
                    "sensitivity",
                    label,
                    s,
                    p,
                    overrides,
                    recalibrate,
                    dispatch=dispatch,
                    deferred_backfill=deferred,
                )
                for s in seeds
                for p in POLICIES
            ]
    log("variant runs")
    variants = run_tasks(tasks, args.workers, log)
    if "5" not in args.skip:
        log("5. arrival feedback")
        fed, report["feedback_iterations"] = arrival_feedback(
            base, args.workers, log, dispatch, deferred
        )
        variants += fed
    for label in dict.fromkeys(o.variant for o in variants):
        comparisons.append(compare(label, base, [o for o in variants if o.variant == label]))
    report["comparisons"] = comparisons
    report["variants"] = [
        {k: v for k, v in asdict(o).items() if k not in ("delays", "finishes")} for o in variants
    ]
    if "7" not in args.skip:
        log("7. hold anomalies")
        report["holds"] = [
            hold_anomalies(0, name, (1_000, MINUTE), dispatch, deferred)
            for name in ("fairdr", "throughput-greedy")
        ]
    report["seconds"] = round(time.perf_counter() - started, 1)
    (out / "validation.json").write_text(json.dumps(report, indent=2, default=str) + "\n", "utf-8")
    log(f"wrote {out / 'validation.json'}")


if __name__ == "__main__":
    main()
