"""Burden-spread analysis of stored feasibility runs, under the pre-registered protocol.

Reads every exported run under RESULTS: one zero-event reference, one throughput-greedy
run and one FairDR run per seed, all on the same hashed workload slice. Computes each
seed's ratio S = max_u x_u / mean_u x_u and every secondary measure, applies the decision
rule, and writes seeds.csv, tenants.csv, summary.json and summary.md to a new OUT folder.
Beside the decision it reports BCa and bootstrap-t intervals of the mean ratio and, for
the paired M1 comparison, the sign-flip permutation test, Holm, the interval set and the
Wilcoxon signed-rank (Pratt) test with the Hodges-Lehmann estimate, or "identical" when
every seed's difference is zero.
Stored runs are never modified; an incomplete or inconsistent set of runs is an error.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.metrics.core import validity
from fairdr.metrics.feasibility import (
    COMPARISON_ID,
    EVALUATED_POLICY,
    INDICATOR_POLICY,
    REQUIRED_SEEDS,
    SENSITIVITY_TAUS_MS,
    THRESHOLD,
    Decision,
    SeedResult,
    decide,
    seed_result,
)
from fairdr.metrics.inference import Interval as InferenceInterval
from fairdr.metrics.inference import (
    PairedComparison,
    bca_interval,
    bootstrap_t_interval,
    compare_family,
)
from fairdr.metrics.stats import Interval, mean, paired_bootstrap, sign_test
from fairdr.metrics.stored import StoredRun, load_runs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec

# Exact fractions summed over 30 seeds can exceed the default 4,300-digit limit on
# integer text conversion; the outputs keep every digit.
sys.set_int_max_str_digits(0)

SLICE_COLUMNS = (
    "job_id",
    "tenant",
    "user",
    "submit_ms",
    "service_ms",
    "gpus",
    "recorded_nodes",
    "carry_over",
    "state",
)
SHARED_CONFIGURATION = ("topology", "power", "checkpoint", "engine", "horizon_ms", "workload_path")
"""Configuration every paired run must share; seed, policy and calendar may differ."""


def read_slice(raw: bytes, stall_ms: int) -> tuple[tuple[JobSpec, ...], frozenset[int]]:
    """Jobs and the CANCELLED job IDs from the seed-free slice.

    Only identity, tenant, submit time, service, GPUs and the checkpoint fields enter the
    metrics; the seeded attributes (active power, predictions, tiers) do not, so they are
    filled with neutral values here.
    """
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    if tuple(reader.fieldnames or ()) != SLICE_COLUMNS:
        raise ValueError("The slice must have exactly the agreed seed-free columns")
    jobs: list[JobSpec] = []
    cancelled: set[int] = set()
    for row in reader:
        service_ms, gpus = int(row["service_ms"]), int(row["gpus"])
        jobs.append(
            JobSpec(
                job_id=int(row["job_id"]),
                tenant=row["tenant"],
                user=row["user"],
                submit_ms=int(row["submit_ms"]),
                service_ms=service_ms,
                predicted_service_ms=service_ms,
                gpus=gpus,
                nodes=int(row["recorded_nodes"]),
                ckpt_interval_ms=None,
                ckpt_stall_ms=stall_ms,
                restore_ms=0,
                active_power_frac_permille=1_000,
                priority_tier=0,
            )
        )
        if row["state"] == "CANCELLED":
            cancelled.add(jobs[-1].job_id)
    if len({job.job_id for job in jobs}) != len(jobs):
        raise ValueError("Duplicate job ID in the slice")
    return tuple(jobs), frozenset(cancelled)


def _events(run: StoredRun) -> tuple[CurtailmentEvent, ...]:
    return tuple(CurtailmentEvent(**event) for event in run.configuration["events"])


def _tenants(configuration: dict[str, Any]) -> tuple[TenantSpec, ...]:
    return tuple(
        TenantSpec(tenant["tenant"], tenant["quota_gpus"], tuple(tenant["node_ids"]))
        for tenant in sorted(
            configuration["topology"]["tenants"], key=lambda t: t["tenant"].encode("utf-8")
        )
    )


def _shared(run: StoredRun) -> tuple[dict[str, Any], str]:
    """The shared configuration, and apart from it ``engine.deferred_backfill``: without
    events no head is deferred, so a zero-event reference serves either setting."""
    shared = {key: run.configuration[key] for key in SHARED_CONFIGURATION}
    engine = dict(shared["engine"])
    deferred = engine.pop("deferred_backfill", "blocked")
    shared["engine"] = engine
    return shared, deferred


def pair_runs(runs: Sequence[StoredRun], seeds: Sequence[int]) -> dict[int, dict[str, StoredRun]]:
    """Group runs as {seed: {"reference": ..., policy: ...}}; anything else is an error."""
    if not runs:
        raise ValueError("No stored runs found")
    shared = _shared(runs[0])[0]
    if len({_shared(run)[1] for run in runs if run.configuration["events"]}) > 1:
        raise ValueError("The curtailed runs differ in engine.deferred_backfill")
    grouped: dict[int, dict[str, list[StoredRun]]] = {}
    for run in runs:
        if _shared(run)[0] != shared:
            raise ValueError(f"{run.path.name}: configuration differs from the other runs")
        role = "reference" if not run.configuration["events"] else run.policy
        if role not in ("reference", EVALUATED_POLICY, INDICATOR_POLICY):
            raise ValueError(f"{run.path.name}: unexpected policy {run.policy!r}")
        grouped.setdefault(run.root_seed, {}).setdefault(role, []).append(run)
    if sorted(grouped) != sorted(seeds):
        raise ValueError(f"Expected seeds {list(seeds)}, found {sorted(grouped)}")
    paired: dict[int, dict[str, StoredRun]] = {}
    for seed, roles in sorted(grouped.items()):
        for role in ("reference", EVALUATED_POLICY, INDICATOR_POLICY):
            found = roles.get(role, [])
            if not found:
                raise ValueError(f"Seed {seed} has no {role} run")
            if len(found) > 1 and (
                role != "reference"
                or any(
                    (run.records.transitions, run.observations)
                    != (found[0].records.transitions, found[0].observations)
                    for run in found[1:]
                )
            ):
                raise ValueError(f"Seed {seed} has conflicting {role} runs")
        if (
            roles[EVALUATED_POLICY][0].configuration["events"]
            != (roles[INDICATOR_POLICY][0].configuration["events"])
        ):
            raise ValueError(f"Seed {seed}: the two policies saw different calendars")
        paired[seed] = {role: found[0] for role, found in roles.items()}
    return paired


def analyze(
    runs: Sequence[StoredRun],
    slice_bytes: bytes,
    *,
    seeds: Sequence[int],
    identity_passed: bool,
    analysis_seed: int = 0,
    required_seeds: int = REQUIRED_SEEDS,
) -> dict[str, Any]:
    """Every per-seed result, the decision and the indicator comparison."""
    digest = hashlib.sha256(slice_bytes).hexdigest()
    if any(run.inputs_sha256 != digest for run in runs):
        raise ValueError("A stored run was produced from a different workload slice")
    paired = pair_runs(runs, seeds)
    configuration = runs[0].configuration
    if configuration["checkpoint"]["interval_ms"] is not None:
        raise ValueError("This analysis assumes periodic checkpoints are disabled")
    if any((run.configuration.get("workload") or {}).get("arrival_shake") for run in runs):
        # read_slice takes each submit time from the slice, unshaken.
        raise ValueError("This analysis assumes arrival shaking is off")
    jobs, cancelled = read_slice(slice_bytes, configuration["checkpoint"]["stall_ms"])
    tenants = _tenants(configuration)
    horizon_ms = configuration["horizon_ms"]

    validities = {
        run.path.name: validity(jobs, run.records, run.observations, horizon_ms) for run in runs
    }
    results: dict[str, list[SeedResult]] = {EVALUATED_POLICY: [], INDICATOR_POLICY: []}
    for seed, roles in paired.items():
        reference = roles["reference"]
        for policy in results:
            run = roles[policy]
            results[policy].append(
                seed_result(
                    seed,
                    policy,
                    valid=validities[run.path.name].valid,
                    jobs=jobs,
                    tenants=tenants,
                    events=_events(run),
                    horizon_ms=horizon_ms,
                    reference=reference.observations,
                    records=run.records,
                    observations=run.observations,
                    cancelled=cancelled,
                )
            )
    decision = decide(
        results[EVALUATED_POLICY],
        all_runs_valid=all(check.valid for check in validities.values()),
        identity_passed=identity_passed,
        analysis_seed=analysis_seed,
        required_seeds=required_seeds,
    )
    m1_diff = [
        evaluated.m1 - indicator.m1
        for evaluated, indicator in zip(
            results[EVALUATED_POLICY], results[INDICATOR_POLICY], strict=True
        )
    ]
    m1_id = f"feasibility.M1.{EVALUATED_POLICY}-{INDICATOR_POLICY}"
    ratios = [result.ratio for result in results[EVALUATED_POLICY] if result.ratio is not None]
    keyed = {"comparison_id": COMPARISON_ID, "analysis_seed": analysis_seed}
    return {
        "results": results,
        "decision": decision,
        "invalid_runs": sorted(name for name, check in validities.items() if not check.valid),
        "validity": {
            name: {"valid": check.valid, **asdict(check)}
            for name, check in sorted(validities.items())
        },
        "indicator_m1_difference": paired_bootstrap(
            m1_diff,
            comparison_id=f"feasibility.M1.{EVALUATED_POLICY}-{INDICATOR_POLICY}",
            analysis_seed=analysis_seed,
        ),
        "indicator_m1_sign_test": sign_test(m1_diff),
        "indicator_m1_inference": compare_family({m1_id: m1_diff}, analysis_seed=analysis_seed)[
            m1_id
        ],
        "ratio_intervals": (
            (bca_interval(ratios, **keyed), bootstrap_t_interval(ratios, **keyed))
            if len(ratios) >= 2
            else ()
        ),
        "cancelled_jobs": len(cancelled),
        "slice_sha256": digest,
        "analysis_seed": analysis_seed,
        "identity_tests": "passed" if identity_passed else "failed",
        "run_identities": {run.path.name: run.manifest["identity"]["run_id"] for run in runs},
    }


def _text(value: object) -> str:
    """Exact fractions as ``p/q``; None as blank; everything else as written."""
    if value is None:
        return ""
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    return str(value)


def _decimal(value: Fraction | float | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    with localcontext() as context:
        context.prec = 17
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def _json(value: Any) -> Any:
    if isinstance(value, Fraction):
        return _text(value)
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return _json(asdict(value))
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _seed_rows(results: dict[str, list[SeedResult]]) -> list[list[str]]:
    rows = []
    for policy, seeds in results.items():
        for result in seeds:
            rows.append(
                [
                    str(result.seed),
                    policy,
                    str(result.valid).lower(),
                    _text(result.ratio),
                    _text(result.direct_ratio),
                    _text(result.gini),
                    repr(result.theil),
                    "" if result.repeat_victim is None else str(result.repeat_victim).lower(),
                    *(_text(result.tau_ratios[tau]) for tau in SENSITIVITY_TAUS_MS),
                    _text(result.ratio_without_cancelled),
                    result.worst_tenant,
                    _text(result.m1),
                    _text(result.m2),
                ]
            )
    return rows


SEED_HEADER = [
    "seed",
    "policy",
    "valid",
    "ratio",
    "direct_ratio",
    "gini",
    "theil",
    "repeat_victim",
    *(f"ratio_tau_{tau}_ms" for tau in SENSITIVITY_TAUS_MS),
    "ratio_without_cancelled",
    "worst_tenant",
    "m1",
    "m2",
]
TENANT_HEADER = [
    "seed",
    "policy",
    "tenant",
    "x",
    "direct_per_quota_ms",
    "attributed_gpu_per_quota_ms",
    "direct_share",
    "leave_out_ratio",
    "exposure_jobs",
    "exposure_gpu_hours",
    "direct_by_event",
]


def _tenant_rows(results: dict[str, list[SeedResult]]) -> list[list[str]]:
    rows = []
    for policy, seeds in results.items():
        for result in seeds:
            for tenant, slowdown in result.tenant_slowdown.items():
                by_event = {
                    str(event_id): _text(burden[tenant])
                    for event_id, burden in result.direct_by_event.items()
                }
                rows.append(
                    [
                        str(result.seed),
                        policy,
                        tenant,
                        _text(slowdown),
                        _text(result.direct_per_quota_ms[tenant]),
                        _text(result.attributed_gpu_per_quota_ms[tenant]),
                        _text(result.direct_share[tenant]),
                        _text(result.leave_one_out[tenant]),
                        str(result.exposure_jobs[tenant]),
                        _text(result.exposure_gpu_hours[tenant]),
                        json.dumps(by_event, sort_keys=True, separators=(",", ":")),
                    ]
                )
    return rows


def _write_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _defined_mean(values: Sequence[Fraction | None]) -> tuple[Fraction | None, int]:
    defined = [value for value in values if value is not None]
    return (mean(defined) if defined else None, len(values) - len(defined))


def secondary(results: Sequence[SeedResult]) -> dict[str, Any]:
    """Seed means of every secondary measure, with counts of undefined seeds."""
    victims = [result.repeat_victim for result in results if result.repeat_victim is not None]
    tenants = list(results[0].tenant_slowdown)
    summary: dict[str, Any] = {
        "direct_ratio": _defined_mean([r.direct_ratio for r in results]),
        "gini": mean([r.gini for r in results]),
        "theil": sum(r.theil for r in results) / len(results),
        "repeat_victim_rate": (
            Fraction(sum(victims), len(victims)) if victims else None,
            len(results) - len(victims),
        ),
        "repeat_victim_chance": Fraction(1, len(tenants)),
        "ratio_without_cancelled": _defined_mean([r.ratio_without_cancelled for r in results]),
        "m1": mean([r.m1 for r in results]),
        "m2": mean([r.m2 for r in results]),
    }
    for tau in SENSITIVITY_TAUS_MS:
        summary[f"ratio_tau_{tau}_ms"] = _defined_mean([r.tau_ratios[tau] for r in results])
    summary["leave_one_out"] = {
        tenant: _defined_mean([r.leave_one_out[tenant] for r in results]) for tenant in tenants
    }
    summary["direct_share"] = {
        tenant: _defined_mean([r.direct_share[tenant] for r in results]) for tenant in tenants
    }
    summary["exposure_jobs"] = {
        tenant: mean([Fraction(r.exposure_jobs[tenant]) for r in results]) for tenant in tenants
    }
    summary["exposure_gpu_hours"] = {
        tenant: mean([r.exposure_gpu_hours[tenant] for r in results]) for tenant in tenants
    }
    return summary


def _interval(interval: Interval | None) -> str:
    if interval is None:
        return "n/a"
    return f"[{interval.lower:.6f}, {interval.upper:.6f}]"


def _bounds(interval: InferenceInterval) -> str:
    if interval.lower is None or interval.upper is None:
        return "undefined"
    return f"[{interval.lower:.6f}, {interval.upper:.6f}]"


def _inference_lines(comparison: PairedComparison) -> list[str]:
    """The paired-inference paragraph for one comparison, or its ties-rule verdict."""
    if comparison.identical:
        return [
            f"Every one of the {comparison.n} seeds has a difference of 0: the policies are "
            "identical on M1, and no test or interval is computed.",
        ]
    lines = [
        f"Seeds positive / negative / zero: {comparison.positive} / {comparison.negative} / "
        f"{comparison.zeros}.",
    ]
    test = comparison.permutation
    if test is not None:
        kind = "exact over all sign patterns" if test.exact else f"{test.flips:,} keyed flips"
        lines.append(
            f"Sign-flip permutation test (studentized, two-sided, {kind}): t = "
            f"{test.statistic:.6f}, p = {_decimal(test.p_value)}; Holm-adjusted p = "
            f"{_decimal(comparison.holm_p)}."
        )
    for interval in comparison.intervals:
        lines.append(
            f"{interval.method} {100 - 100 * float(interval.alpha):g}% interval: "
            f"{_bounds(interval)}"
            + (f" ({interval.resamples:,} resamples)." if interval.resamples else ".")
        )
    wilcoxon = comparison.wilcoxon
    if wilcoxon is not None:
        lines.append(
            f"Wilcoxon signed-rank (Pratt, {wilcoxon.method}): R+ = {_decimal(wilcoxon.r_plus)}, "
            f"R- = {_decimal(wilcoxon.r_minus)}, p = {wilcoxon.p_value:.6f}; Hodges-Lehmann "
            f"estimate {_decimal(wilcoxon.hodges_lehmann)}."
        )
    return lines


def markdown(analysis: dict[str, Any]) -> str:
    decision: Decision = analysis["decision"]
    results = analysis["results"]
    evaluated = secondary(results[EVALUATED_POLICY])
    lines = [
        "# Burden-spread analysis",
        "",
        f"Outcome: **{decision.outcome}**"
        + (f" ({'; '.join(decision.reasons)})" if decision.reasons else ""),
        "",
        "| Quantity | Value |",
        "|---|---|",
        f"| Seeds | {decision.seeds} ({decision.seeds_without_ratio} without S) |",
        f"| Mean S | {_decimal(decision.mean_ratio)} |",
        f"| Student t 95% interval | {_interval(decision.t_interval)} |",
        f"| Bootstrap percentile 95% interval | {_interval(decision.bootstrap_interval)} |",
        f"| Lower end used | {_decimal(decision.lower)} (threshold {_decimal(THRESHOLD)}) |",
        f"| Monte Carlo standard error | {_decimal(decision.monte_carlo_se)} |",
        *(
            f"| {interval.method} 95% interval (sensitivity) | {_bounds(interval)} |"
            for interval in analysis["ratio_intervals"]
        ),
        f"| Mean M1 / M2 | {_decimal(evaluated['m1'])} / {_decimal(evaluated['m2'])} |",
        f"| Concentrated but small | {str(decision.concentrated_but_small).lower()} |",
        f"| Invalid runs | {len(analysis['invalid_runs'])} |",
        "",
        "## Per-seed S",
        "",
        "| Seed | throughput-greedy S | FairDR S | M1 (greedy) | worst tenant |",
        "|---|---|---|---|---|",
    ]
    for greedy, fair in zip(results[EVALUATED_POLICY], results[INDICATOR_POLICY], strict=True):
        lines.append(
            f"| {greedy.seed} | {_decimal(greedy.ratio)} | {_decimal(fair.ratio)} "
            f"| {_decimal(greedy.m1)} | {greedy.worst_tenant} |"
        )
    lines += ["", "## Secondary measures (throughput-greedy, seed means)", ""]
    lines += ["| Measure | Mean | Seeds undefined |", "|---|---|---|"]
    for name in (
        "direct_ratio",
        "repeat_victim_rate",
        *(f"ratio_tau_{tau}_ms" for tau in SENSITIVITY_TAUS_MS),
        "ratio_without_cancelled",
    ):
        value, undefined = evaluated[name]
        lines.append(f"| {name} | {_decimal(value)} | {undefined} |")
    lines.append(f"| gini | {_decimal(evaluated['gini'])} | 0 |")
    lines.append(f"| theil | {_decimal(evaluated['theil'])} | 0 |")
    lines.append(f"| repeat_victim_chance | {_decimal(evaluated['repeat_victim_chance'])} | 0 |")
    lines += ["", "| Tenant | Leave-out S | Direct share | Exposure jobs | Exposure GPU-h |"]
    lines.append("|---|---|---|---|---|")
    for tenant, (ratio, _) in evaluated["leave_one_out"].items():
        lines.append(
            f"| {tenant} | {_decimal(ratio)} | {_decimal(evaluated['direct_share'][tenant][0])} "
            f"| {_decimal(evaluated['exposure_jobs'][tenant])} "
            f"| {_decimal(evaluated['exposure_gpu_hours'][tenant])} |"
        )
    diff: Interval = analysis["indicator_m1_difference"]
    test = analysis["indicator_m1_sign_test"]
    lines += [
        "",
        "## FairDR indicator (descriptive)",
        "",
        f"Paired M1 difference, throughput-greedy minus FairDR: mean {_decimal(diff.estimate)}, "
        f"95% bootstrap {_interval(diff)}; sign test {test.positive} positive, "
        f"{test.negative} negative, {test.ties} ties, p = {_decimal(test.p_value)}.",
        "",
        "## Paired inference on the indicator (descriptive)",
        "",
        *(f"- {line}" for line in _inference_lines(analysis["indicator_m1_inference"])),
        "",
    ]
    return "\n".join(lines)


def _code_state() -> dict[str, Any]:
    """The commit of this script's checkout and whether it had uncommitted changes."""

    def git(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=False, cwd=Path(__file__).parent
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "clean": None if status is None else not status}


def write_outputs(analysis: dict[str, Any], out: Path) -> None:
    """Write the four output files into a new folder; an existing folder is an error."""
    out.mkdir(parents=True, exist_ok=False)
    results = analysis["results"]
    _write_csv(out / "seeds.csv", SEED_HEADER, _seed_rows(results))
    _write_csv(out / "tenants.csv", TENANT_HEADER, _tenant_rows(results))
    summary = {
        "decision": analysis["decision"],
        "secondary": {policy: secondary(seeds) for policy, seeds in results.items()},
        "indicator_m1_difference": analysis["indicator_m1_difference"],
        "indicator_m1_sign_test": analysis["indicator_m1_sign_test"],
        "indicator_m1_inference": analysis["indicator_m1_inference"],
        "ratio_intervals": analysis["ratio_intervals"],
        "invalid_runs": analysis["invalid_runs"],
        "validity": analysis["validity"],
        "cancelled_jobs": analysis["cancelled_jobs"],
        "slice_sha256": analysis["slice_sha256"],
        "run_identities": analysis["run_identities"],
        "analysis_seed": analysis["analysis_seed"],
        "identity_tests": analysis["identity_tests"],
        "analysis_code": _code_state(),
    }
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(_json(summary), sort_keys=True, indent=2) + "\n")
    with (out / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown(analysis))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Folder of exported run directories")
    parser.add_argument("--slice", type=Path, required=True, help="The hashed workload slice")
    parser.add_argument(
        "--identity",
        choices=("passed", "failed"),
        required=True,
        help="Outcome of the zero-event identity tests at the analysed code commit",
    )
    parser.add_argument("--out", type=Path, required=True, help="New folder for the outputs")
    parser.add_argument("--analysis-seed", type=int, default=0)
    args = parser.parse_args(argv)
    analysis = analyze(
        load_runs(args.results),
        args.slice.read_bytes(),
        seeds=range(REQUIRED_SEEDS),
        identity_passed=args.identity == "passed",
        analysis_seed=args.analysis_seed,
    )
    write_outputs(analysis, args.out)
    print(f"{analysis['decision'].outcome}: wrote {args.out}")


if __name__ == "__main__":
    main()
