"""Where each tenant's harm comes from, per policy, on a sample with forked attribution.

For every policy and seed, each tenant's attributed delay is split, summed over its jobs
and events, into the event's direct ledger time by charge kind (pause, signal checkpoint,
restore, rollback, deferral), the indirect delay (ungated, and gated) and the residual
after the window. Gated M1, M2 and wasted GPU-hours come from the same calculator and gate
as the gated headline (the shaken-pair gate by default). The zero-event reference's draw
before each event is checked against the calendar's P_ref. Writes runs.csv, tenants.csv
and summary.md to a new OUT folder.
"""

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.config import RunConfig, load_config
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.experiments.sweep import load_calendar
from fairdr.metrics.core import TAU_MS, all_charges, isolated_runtime_ms
from fairdr.metrics.forked import ForkedMetricsCalculator
from fairdr.metrics.placebo import PLACEBO_K
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.events import reference_power_at

sys.set_int_max_str_digits(0)

POLICIES = (
    "fairdr",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
    "astraea-style",
    "fixed-priority",
    "round-robin-burden",
    "least-debt-first",
    "water-filling",
)
KINDS = ("pause", "signal_checkpoint", "restore", "rollback", "defer")
HOUR_MS = 3_600_000


def configured(base: RunConfig, seed: int, policy: str) -> RunConfig:
    """``fairdr`` takes the base eta; ``fairdr eta=X`` and ``fairdr admission`` vary it."""
    raw = base.model_dump()
    raw["root_seed"] = seed
    name, _, option = policy.partition(" ")
    if name in ("least-debt-first", "water-filling"):
        name = "fairdr"
    raw["policy"]["name"] = name
    if option.startswith("eta="):
        raw["policy"]["scoring"]["eta"] = option.removeprefix("eta=")
    elif option == "admission":
        raw["policy"]["admission_aware"] = True
    elif option:
        raise ValueError(f"Unknown policy option {option!r}")
    return RunConfig.model_validate(raw)


def make_policy(config: RunConfig, policy: str, inputs: EngineInputs) -> CurtailmentPolicy[Any]:
    if policy == "least-debt-first":
        return LeastDebtFirst(config.policy.scoring)
    if policy == "water-filling":
        return WaterFilling(config.policy.scoring)
    return build_policy(config, inputs.tenants, config.root_seed, inputs.events)


def one_run(task: tuple[str, str, int, str, int]) -> dict[str, Any]:
    config_path, events_path, seed, policy, placebos = task
    config = configured(load_config(Path(config_path)), seed, policy)
    jobs = HeliosSliceAdapter.for_config(config).load(Path(config.workload_path), root_seed=seed)
    calendar = load_calendar(Path(events_path))[seed]
    inputs = build_engine_inputs(config, jobs, calendar)
    reference_inputs = build_engine_inputs(config, jobs, ())
    reference = engine.create_sim(
        reference_inputs, build_policy(config, inputs.tenants, seed, reference_inputs.events)
    )
    engine.run_until(reference, reference_inputs.horizon_ms)
    transitions = engine.records(reference).transitions
    initial = transitions[0].power_before_w if transitions else 0
    calibrated = {
        row["event_id"]: int(row["P_ref"])
        for row in csv.DictReader(Path(events_path).open(encoding="utf-8"))
        if int(row["seed"]) == seed
    }
    p_ref_mismatches = sum(
        reference_power_at(transitions, event.start_ms, initial) != calibrated[str(event.event_id)]
        for event in inputs.events
    )
    forked = run_attribution(
        inputs,
        make_policy(config, policy, inputs),
        placebos=placebos,
        shakes=placebos,
        root_seed=seed,
    )
    metrics = ForkedMetricsCalculator(
        inputs.jobs,
        inputs.tenants,
        inputs.events,
        inputs.horizon_ms,
        window_ms=forked.window_ms,
        k=PLACEBO_K,
    ).evaluate(
        engine.observe_jobs(reference),
        forked.records,
        forked.observations,
        forked.attributions,
        forked.placebos,
        forked.shakes,
    )
    gating = metrics.shaken if metrics.gate == "shaken" else metrics.tests
    gates = {(test.event_id, test.tenant): test.gated_in for test in gating}
    tenants = [tenant.tenant for tenant in inputs.tenants]
    split: dict[str, dict[str, int]] = {
        name: dict.fromkeys(
            (*KINDS, "direct", "indirect", "indirect_gated", "residual", "attributed"), 0
        )
        for name in tenants
    }
    for record in forked.attributions:
        row = split[record.tenant]
        row["direct"] += record.direct_ms
        row["indirect"] += record.indirect_ms
        row["indirect_gated"] += record.indirect_ms if gates[record.event_id, record.tenant] else 0
        row["residual"] += record.residual_ms
        row["attributed"] += record.attributed_ms
    event_ids = {event.event_id for event in inputs.events}
    by_job: dict[int, dict[str, int]] = defaultdict(lambda: dict.fromkeys(KINDS, 0))
    for charge in all_charges(forked.records, forked.observations):
        if charge.cause_event_id in event_ids:
            split[charge.tenant][charge.kind] += charge.duration_ms
            by_job[charge.job_id][charge.kind] += charge.duration_ms
    run = metrics.run
    # x_u = mean over the tenant's exposed jobs of A*_j / max(R_j, tau); split A*_j into the
    # event's own ledger time by kind (direct plus residual) and the gated indirect delay.
    specs = {job.job_id: job for job in inputs.jobs}
    gated_indirect: dict[int, int] = defaultdict(int)
    for record in forked.attributions:
        if gates[record.event_id, record.tenant]:
            gated_indirect[record.job_id] += record.indirect_ms
    parts: dict[str, dict[str, Fraction]] = {
        name: dict.fromkeys((*KINDS, "indirect", "unmatched"), Fraction(0)) for name in tenants
    }
    members: dict[str, list[int]] = defaultdict(list)
    for job_id in run.exposure:
        members[specs[job_id].tenant].append(job_id)
    for name in tenants:
        for job_id in members[name]:
            scale = Fraction(
                1, max(isolated_runtime_ms(specs[job_id]), TAU_MS) * len(members[name])
            )
            for kind in KINDS:
                parts[name][kind] += by_job[job_id][kind] * scale
            parts[name]["indirect"] += gated_indirect[job_id] * scale
        parts[name]["unmatched"] = run.tenant_slowdown[name] - sum(parts[name].values())
    summary = {
        "policy": policy,
        "seed": seed,
        "M1": run.worst_slowdown,
        "worst_tenant": run.worst_tenant,
        "M2": run.mean_slowdown,
        "wasted_gpu_h": run.wasted_gpu_hours,
        "cap_violations": len(forked.records.violations),
        "p_ref_mismatches": p_ref_mismatches,
        "gate": metrics.gate,
        "gated_in": sum(test.gated_in for test in gating),
        "testable": sum(test.testable for test in gating),
    }
    rows = [
        {
            "policy": policy,
            "seed": seed,
            "tenant": name,
            "x_u": run.tenant_slowdown[name],
            "ledger_debt_min": run.ledger_debt_ms[name] / 60_000,
            **{f"{key}_h": Fraction(value, HOUR_MS) for key, value in split[name].items()},
            **{f"x_{key}": value for key, value in parts[name].items()},
        }
        for name in tenants
    ]
    return {"run": summary, "tenants": rows}


def _fmt(value: Any) -> str:
    return f"{float(value):.6g}" if isinstance(value, Fraction | Decimal) else str(value)


def _write(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows({key: _fmt(value) for key, value in row.items()} for row in rows)


def summarize(runs: Sequence[dict[str, Any]], tenants: Sequence[dict[str, Any]]) -> str:
    policies = list(dict.fromkeys(row["policy"] for row in runs))
    lines = [
        "| Policy | Mean M1 | Mean M2 | Mean wasted GPU-h | Worst tenant (seeds) "
        "| P_ref mismatches |",
        "|---|---|---|---|---|---|",
    ]
    for policy in policies:
        mine = [row for row in runs if row["policy"] == policy]
        worst: dict[str, int] = defaultdict(int)
        for row in mine:
            worst[row["worst_tenant"]] += 1
        n = len(mine)
        lines.append(
            f"| {policy} | {float(sum(r['M1'] for r in mine) / n):.2f} "
            f"| {float(sum(r['M2'] for r in mine) / n):.2f} "
            f"| {float(sum(r['wasted_gpu_h'] for r in mine) / n):.1f} "
            f"| {', '.join(f'{name} {count}' for name, count in sorted(worst.items()))} "
            f"| {sum(r['p_ref_mismatches'] for r in mine)} |"
        )
    columns = (
        "x_u",
        *(f"x_{kind}" for kind in KINDS),
        "x_indirect",
        "x_unmatched",
        *(f"{kind}_h" for kind in KINDS),
        "indirect_h",
        "indirect_gated_h",
        "residual_h",
    )
    names = sorted({row["tenant"] for row in tenants}, key=str.encode)
    lines += [
        "",
        "Per tenant, mean over seeds: gated attributed slowdown x_u and its split into each "
        "event's own ledger time by kind (direct plus residual) and gated indirect delay; then "
        "job-hours of ledger time by kind, indirect (ungated, gated) and residual.",
        "",
        "| Policy | Tenant | " + " | ".join(columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]
    for policy in policies:
        for name in names:
            mine = [r for r in tenants if r["policy"] == policy and r["tenant"] == name]
            values = [sum((Fraction(r[c]) for r in mine), Fraction()) / len(mine) for c in columns]
            lines.append(
                f"| {policy} | {name} | " + " | ".join(f"{float(v):.2f}" for v in values) + " |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Sample run configuration")
    parser.add_argument("--events", required=True, help="Calibrated calendar CSV")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--policies", nargs="+", default=list(POLICIES))
    parser.add_argument(
        "--placebos",
        type=int,
        default=PLACEBO_K,
        help="Placebo branches and shaken pairs per event",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    tasks = [
        (args.config, args.events, seed, policy, args.placebos)
        for policy in args.policies
        for seed in args.seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one_run, tasks))
    runs = [result["run"] for result in results]
    tenants = [row for result in results for row in result["tenants"]]
    _write(args.out / "runs.csv", runs)
    _write(args.out / "tenants.csv", tenants)
    summary = summarize(runs, tenants)
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
