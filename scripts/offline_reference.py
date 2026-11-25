"""Run both offline references and every policy on small instances cut from the sample.

Each instance keeps some tenants of the two-day sample with their nodes, the jobs those
tenants submitted before a cutoff (optionally only gangs of at least ``min_gpus``), and the
sample's seed-0 calendar, optionally with a third evening event. Targets are recalibrated
on the slice: 25 percent below the slice's zero-event draw just before each start, as the
sample calendar was calibrated. Writes ``results.json`` and prints a Markdown table.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns
from typing import Any, get_args

from fairdr.config import PolicyName, RunConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.experiments.sweep import load_calendar
from fairdr.metrics.core import WINDOW_MS, exposure_set
from fairdr.model.inputs import CurtailmentEvent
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
    supersets: bool = False
    holds: bool = False


INSTANCES = (
    Instance("gl-3e", ("vcvGl",), 48, evening=True, supersets=True, holds=True),
    Instance("jsw-gl", ("vcJsw", "vcvGl"), 42, min_gpus=16),
    Instance("keu-gl", ("vcKeu", "vcvGl"), 30, min_gpus=2),
    Instance("yvn-gl", ("vcYVn", "vcvGl"), 30, min_gpus=2, supersets=True),
)


def build(
    base: RunConfig, calendar: Sequence[CurtailmentEvent], root: Path, instance: Instance
) -> tuple[RunConfig, EngineInputs]:
    raw = base.model_dump()
    raw["topology"]["tenants"] = [
        tenant for tenant in raw["topology"]["tenants"] if tenant["tenant"] in instance.tenants
    ]
    config = RunConfig.model_validate(raw)
    jobs = HeliosSliceAdapter(None, config.checkpoint, config.workload).load(
        root / config.workload_path, root_seed=config.root_seed
    )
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
        replace(inputs, events=()), build_policy(config, inputs.tenants, config.root_seed)
    )
    engine.run_until(reference, inputs.horizon_ms)
    transitions = engine.records(reference).transitions
    initial = sum(
        inputs.power.host_w + node.gpu_count * inputs.power.bare_idle_w for node in inputs.nodes
    )
    calibrated = tuple(
        replace(
            event,
            target_w=target_from_reference(
                reference_power_at(transitions, event.start_ms, initial), 250
            ),
        )
        for event in inputs.events
    )
    return config, replace(inputs, events=calibrated)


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
    window_ms: int,
) -> dict[str, Any]:
    config, inputs = build(base, calendar, root, instance)
    limits = SearchLimits(max_jobs=150, max_candidates=14, max_options=3_000, max_leaves=5_000)
    spaces = [(instance.supersets, instance.holds), (False, False)]
    exact: SearchResult | None = None
    for supersets, holds in dict.fromkeys(spaces):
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
    policies: dict[str, Any] = {}
    for name in get_args(PolicyName.__value__):
        raw = config.model_dump()
        raw["policy"]["name"] = name
        policy_config = RunConfig.model_validate(raw)
        started = perf_counter_ns()
        outcome = evaluate_policy(
            inputs,
            build_policy(policy_config, inputs.tenants, config.root_seed),
            window_ms=window_ms,
            reference=reference,
        )
        policies[name] = {
            "forked": _values(outcome.forked),
            "global": _values(outcome.global_values),
            "m1_forked": str(worst(outcome.forked)),
            "m1_global": str(worst(outcome.global_values)),
            "valid": outcome.valid,
            "wall_s": (perf_counter_ns() - started) / 1e9,
        }
    relaxation: BoundResult = lower_bound(inputs, reference, exposure, settings=settings)
    best_forked, best_global = exact.best_forked, exact.best_global
    return {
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
            "intervals": relaxation.intervals,
            "wall_s": relaxation.wall_time_ns / 1e9,
        },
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


def main() -> None:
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
    args = parser.parse_args()
    base = RunConfig.model_validate(json.loads((args.root / args.sweep).read_text())["base"])
    calendar = load_calendar(args.root / args.calendar)[base.root_seed]
    settings = SolverSettings(
        seed=0,
        workers=args.workers,
        deterministic_time=args.deterministic_time,
        wall_time_s=args.wall_time,
        lexicographic=True,
    )
    chosen = [item for item in INSTANCES if not args.instance or item.name in args.instance]
    results = []
    output = args.root / args.output
    output.mkdir(parents=True, exist_ok=True)
    for instance in chosen:
        result = run_instance(base, calendar, args.root, instance, settings, WINDOW_MS)
        results.append(result)
        (output / f"{instance.name}.json").write_text(
            json.dumps(result, indent=1, default=str), encoding="utf-8"
        )
        print(table([result]), flush=True)
    print(table(results))


if __name__ == "__main__":
    main()
