"""Run both offline references and every policy on small instances cut from the sample.

Each instance keeps some tenants of the two-day sample with their nodes, the jobs those
tenants submitted before a cutoff (optionally only gangs of at least ``min_gpus``), and the
sample's seed-0 calendar, optionally with a third evening event. Targets are recalibrated
on the slice: 25 percent below the slice's zero-event draw just before each start, as the
sample calendar was calibrated. R1 runs in the default action space (supersets and
holds), falling back to holds only, supersets only and the irredundant space when an
instance exceeds the leaf limit. It scores every configurable policy (``PolicyName``: the
baselines and the least-debt-first and water-filling reference policies included), and it
solves R2 with and without the resume rule, and with the admission rule added.
``--dispatch`` and ``--deferred-backfill`` override the base's engine settings; EASY
backfill reads the scheduler history file beside the slice, and R2 then drops its
FIFO-start order. ``--window-ms`` fixes the attribution window (default: to the next
notice). Writes one JSON file per instance and prints a Markdown table.
"""

import argparse
import json
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from typing import Any, get_args

from fairdr.config import EngineConfig, PolicyName, RunConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.experiments.sweep import load_calendar
from fairdr.metrics.core import WINDOW_MS, exposure_set
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobObservation
from fairdr.offline.bound import BoundResult, SolverSettings, lower_bound
from fairdr.offline.objective import TenantValues, worst
from fairdr.offline.scripted import InstanceTooLargeError
from fairdr.offline.search import (
    SearchLimits,
    SearchResult,
    evaluate_policy,
    reference_observations,
    search,
)
from fairdr.policies.api import CurtailmentPolicy
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.events import reference_power_at, target_from_reference

HOUR_MS = 3_600_000
EVENING = CurtailmentEvent(3, 25 * HOUR_MS + HOUR_MS // 2, 26 * HOUR_MS, 29 * HOUR_MS, 0)
"""A third event on the first night, between the sample's two afternoon events."""


@dataclass(frozen=True, slots=True)
class Instance:
    name: str
    tenants: tuple[str, ...]
    cutoff_h: int
    min_gpus: int = 1
    evening: bool = False


INSTANCES = (
    Instance("gl-3e", ("vcvGl",), 48, evening=True),
    Instance("jsw-gl", ("vcJsw", "vcvGl"), 42, min_gpus=16),
    Instance("keu-gl", ("vcKeu", "vcvGl"), 30, min_gpus=2),
    Instance("yvn-gl", ("vcYVn", "vcvGl"), 30, min_gpus=2),
)
SPACES = ((True, True), (False, True), (True, False), (False, False))
"""(supersets, holds) in the order tried: the default first, the irredundant space last."""
DISPATCHERS: tuple[str, ...] = get_args(EngineConfig.model_fields["dispatch"].annotation)
DEFERRED_BACKFILL: tuple[str, ...] = get_args(
    EngineConfig.model_fields["deferred_backfill"].annotation
)


def with_engine(
    base: RunConfig, *, dispatch: str | None = None, deferred_backfill: str | None = None
) -> RunConfig:
    """The base configuration with the given engine settings replaced; ``None`` keeps one."""
    changes = {
        key: value
        for key, value in (("dispatch", dispatch), ("deferred_backfill", deferred_backfill))
        if value is not None
    }
    if not changes:
        return base
    raw = base.model_dump()
    raw["engine"].update(changes)
    return RunConfig.model_validate(raw)


def build(
    base: RunConfig, calendar: Sequence[CurtailmentEvent], root: Path, instance: Instance
) -> tuple[RunConfig, EngineInputs, dict[int, int]]:
    raw = base.model_dump()
    raw["topology"]["tenants"] = [
        tenant for tenant in raw["topology"]["tenants"] if tenant["tenant"] in instance.tenants
    ]
    config = RunConfig.model_validate(raw)
    jobs = HeliosSliceAdapter(
        None,
        config.checkpoint,
        config.workload,
        require_history=config.reads_scheduler_history,
        horizon_ms=config.horizon_ms,
    ).load(root / config.workload_path, root_seed=config.root_seed)
    kept = tuple(
        job
        for job in jobs
        if job.tenant in instance.tenants
        and job.submit_ms < instance.cutoff_h * HOUR_MS
        and job.gpus >= instance.min_gpus
    )
    events = [*calendar, *((EVENING,) if instance.evening else ())]
    inputs = build_engine_inputs(config, kept, events)
    reference = engine.create_sim(
        replace(inputs, events=()), build_policy(config, inputs.tenants, config.root_seed, ())
    )
    engine.run_until(reference, inputs.horizon_ms)
    transitions = engine.records(reference).transitions
    initial = sum(
        inputs.power.host_w + node.gpu_count * inputs.power.bare_idle_w for node in inputs.nodes
    )
    draws = {
        event.event_id: reference_power_at(transitions, event.start_ms, initial)
        for event in inputs.events
    }
    calibrated = tuple(
        replace(event, target_w=target_from_reference(draws[event.event_id], 250))
        for event in inputs.events
    )
    return config, replace(inputs, events=calibrated), draws


def policy_roster(
    config: RunConfig, inputs: EngineInputs, draws: dict[int, int]
) -> dict[str, CurtailmentPolicy[Any]]:
    """Every configurable policy, built for this instance's calendar and reference draws."""
    roster: dict[str, CurtailmentPolicy[Any]] = {}
    for name in get_args(PolicyName.__value__):
        raw = config.model_dump()
        raw["policy"]["name"] = name
        roster[name] = build_policy(
            RunConfig.model_validate(raw), inputs.tenants, config.root_seed, inputs.events, draws
        )
    return roster


def score_policies(
    config: RunConfig,
    inputs: EngineInputs,
    reference: Sequence[JobObservation],
    window_ms: int | None,
    draws: dict[int, int],
) -> dict[str, Any]:
    """Each roster policy's tenant slowdowns, M1 under both delays, cap validity and time."""
    policies: dict[str, Any] = {}
    for name, policy in policy_roster(config, inputs, draws).items():
        started = perf_counter_ns()
        outcome = evaluate_policy(inputs, policy, window_ms=window_ms, reference=reference)
        policies[name] = {
            "forked": _values(outcome.forked),
            "global": _values(outcome.global_values),
            "m1_forked": str(worst(outcome.forked)),
            "m1_global": str(worst(outcome.global_values)),
            "valid": outcome.valid,
            "wall_s": (perf_counter_ns() - started) / 1e9,
        }
    return policies


def base_commit(root: Path) -> str:
    """The checked-out commit, recorded with each result; empty outside a Git checkout."""
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _bound_row(result: BoundResult) -> dict[str, Any]:
    return {
        "status": result.status,
        "lower_bound": None if result.lower_bound is None else str(result.lower_bound),
        "stages": [asdict(stage) for stage in result.stages],
        "wall_s": result.wall_time_ns / 1e9,
    }


def _values(values: TenantValues) -> dict[str, str]:
    return {tenant: str(value) for tenant, value in values}


def _float(value: Fraction | None) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


def run_instance(
    base: RunConfig,
    calendar: Sequence[CurtailmentEvent],
    root: Path,
    instance: Instance,
    settings: SolverSettings,
    window_ms: int | None,
) -> dict[str, Any]:
    config, inputs, draws = build(base, calendar, root, instance)
    limits = SearchLimits(max_jobs=150, max_candidates=14, max_options=3_000, max_leaves=20_000)
    exact: SearchResult | None = None
    for supersets, holds in SPACES:
        try:
            exact = search(
                inputs,
                window_ms=window_ms,
                supersets=supersets,
                holds=holds,
                limits=limits,
                config=config.policy.scoring,
            )
            break
        except InstanceTooLargeError as error:
            print(f"{instance.name}: {error}; trying a smaller action space", flush=True)
    if exact is None:
        raise InstanceTooLargeError(f"{instance.name} exceeds the search limits")
    reference = reference_observations(inputs)
    exposure = exposure_set(
        inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=window_ms
    )
    policies = score_policies(config, inputs, reference, window_ms, draws)
    relaxation: BoundResult = lower_bound(inputs, reference, exposure, settings=settings)
    plain: BoundResult = lower_bound(
        inputs, reference, exposure, resume_rule=False, settings=settings
    )
    admitted: BoundResult = lower_bound(
        inputs, reference, exposure, admission_rule=True, settings=settings
    )
    best_forked, best_global = exact.best_forked, exact.best_global
    return {
        "base": base_commit(root),
        "dispatch": config.engine.dispatch,
        "deferred_backfill": config.engine.deferred_backfill,
        "window_ms": window_ms,
        "instance": asdict(instance),
        "jobs": len(inputs.jobs),
        "events": [asdict(event) for event in inputs.events],
        "r1": {
            "supersets": exact.supersets,
            "holds": exact.holds,
            "leaves": exact.leaves,
            "invalid_leaves": exact.invalid_leaves,
            "merged_states": exact.merged_states,
            "options": exact.options,
            "wall_s": exact.wall_time_ns / 1e9,
            "best_forked": None
            if best_forked is None
            else {"plan": best_forked.plan, "values": _values(best_forked.forked)},
            "best_global": None
            if best_global is None
            else {"plan": best_global.plan, "values": _values(best_global.global_values)},
            "m1_forked": None if best_forked is None else str(worst(best_forked.forked)),
            "m1_global": None if best_global is None else str(worst(best_global.global_values)),
            "forked_front": len(exact.forked_front),
            "global_front": len(exact.global_front),
        },
        "r2": {
            "status": relaxation.status,
            "lower_bound": None if relaxation.lower_bound is None else str(relaxation.lower_bound),
            "relaxed": None if relaxation.relaxed is None else _values(relaxation.relaxed),
            "stages": [asdict(stage) for stage in relaxation.stages],
            "time_unit_ms": relaxation.time_unit_ms,
            "fifo_starts": relaxation.fifo_starts,
            "intervals": relaxation.intervals,
            "resume_constraints": relaxation.resume_constraints,
            "wall_s": relaxation.wall_time_ns / 1e9,
        },
        "r2_without_resume_rule": _bound_row(plain),
        "r2_with_admission_rule": _bound_row(admitted),
        "policies": policies,
    }


def table(results: Sequence[dict[str, Any]]) -> str:
    lines = [
        "| Instance | Policy | M1 forked | R1 forked | Ratio | M1 global | R1 global | R2 bound |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for result in results:
        r1f = result["r1"]["m1_forked"]
        r1g = result["r1"]["m1_global"]
        bound = result["r2"]["lower_bound"]
        for name, outcome in result["policies"].items():
            m1f = Fraction(outcome["m1_forked"])
            ratio = (
                "n/a" if r1f is None or Fraction(r1f) == 0 else f"{float(m1f / Fraction(r1f)):.3f}"
            )
            lines.append(
                f"| {result['instance']['name']} | {name} | {float(m1f):.4f} | "
                f"{_float(None if r1f is None else Fraction(r1f))} | {ratio} | "
                f"{float(Fraction(outcome['m1_global'])):.4f} | "
                f"{_float(None if r1g is None else Fraction(r1g))} | "
                f"{_float(None if bound is None else Fraction(bound))} |"
            )
    return "\n".join(lines)


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path())
    parser.add_argument(
        "--sweep", type=Path, default=Path("data/interim/offline-reference/sample-sweep.json")
    )
    parser.add_argument(
        "--calendar", type=Path, default=Path("data/interim/offline-reference/sample-events.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("data/results/offline-reference"))
    parser.add_argument("--instance", action="append", help="Run only these instance names")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--deterministic-time", type=float, default=300.0)
    parser.add_argument("--wall-time", type=float, default=1_800.0)
    parser.add_argument(
        "--dispatch",
        choices=DISPATCHERS,
        help="Dispatcher for every run (default: the sweep base's engine.dispatch)",
    )
    parser.add_argument(
        "--deferred-backfill",
        choices=DEFERRED_BACKFILL,
        help="EASY backfill behind deferred heads (default: the sweep base's setting)",
    )
    parser.add_argument(
        "--window-ms",
        type=int,
        default=WINDOW_MS,
        help="Fixed attribution window after each event's end (default: to the next notice)",
    )
    return parser


def main() -> None:
    args = arguments().parse_args()
    base = with_engine(
        RunConfig.model_validate(json.loads((args.root / args.sweep).read_text())["base"]),
        dispatch=args.dispatch,
        deferred_backfill=args.deferred_backfill,
    )
    calendar = load_calendar(args.root / args.calendar)[base.root_seed]
    settings = SolverSettings(
        seed=0,
        workers=args.workers,
        deterministic_time=args.deterministic_time,
        wall_time_s=args.wall_time,
    )
    chosen = [item for item in INSTANCES if not args.instance or item.name in args.instance]
    results = []
    output = args.root / args.output
    output.mkdir(parents=True, exist_ok=True)
    for instance in chosen:
        result = run_instance(base, calendar, args.root, instance, settings, args.window_ms)
        results.append(result)
        (output / f"{instance.name}.json").write_text(
            json.dumps(result, indent=1, default=str), encoding="utf-8"
        )
        print(table([result]), flush=True)
    print(table(results))


if __name__ == "__main__":
    main()
