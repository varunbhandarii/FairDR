"""Gated headline metrics of exported runs with forked attribution.

For each exported run with attribution, the run's inputs are rebuilt from its manifest and
its hashed workload slice, the zero-event reference of the same seed and model is found
among stored runs, and the gated metrics are evaluated: ``A*(j,e) = Ddir + R + G * I`` per
job and event, with ``G`` from the placebo test of each (tenant, event). The window and
the number of placebo branches come from the run's own manifest.

The gate ``none`` sets ``G = 1`` for every pair (``A* = A + R``), for runs exported with
the counterfactual branch only. A testing gate refuses runs exported without its
statistics, since it would gate out all their indirect harm.

One analysis is one experiment: runs are labelled by policy (and eta for FairDR), every
label is paired with the baseline by seed, and all comparisons form one Holm family. Runs
that differ in any other setting are therefore refused (``check_one_experiment``), never
pooled.
"""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.config import AttributionConfig, EngineConfig, PolicyConfig, RunConfig, WorkloadConfig
from fairdr.core.engine import EngineInputs
from fairdr.experiments.identity import canonical_config
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.metrics.core import Validity, validity
from fairdr.metrics.forked import ForkedMetrics, ForkedMetricsCalculator
from fairdr.metrics.inference import (
    FLIPS,
    RESAMPLES_95,
    RESAMPLES_ADJUSTED,
    PairedComparison,
    compare_family,
)
from fairdr.metrics.placebo import GATES, DoseTest, Gating, ShakenTest, ungated_pairs
from fairdr.metrics.stored import StoredRun, load_run, load_runs
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobObservation
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import history_path

SHARED_CONFIGURATION = ("topology", "power", "checkpoint", "engine", "horizon_ms", "workload_path")
"""Configuration a run and its zero-event reference must share. Policy, calendar, the
prediction scenario and ``engine.deferred_backfill`` may differ: without events no policy
acts, predictions are unused and no head is deferred. Arrival shaking moves the arrivals,
so a shaken run also needs a shaken reference."""
GPU_HOUR_MS = 3_600_000


def gated_metrics(
    inputs: EngineInputs,
    reference: Sequence[JobObservation],
    run: StoredRun,
    *,
    gate: str = "shaken",
) -> ForkedMetrics:
    """The gated metrics of one stored run with attribution, against its reference.

    ``gate`` is ``shaken`` (the shaken-pair sign test, default), ``floor`` (the 1 s
    placebo floor), ``dose`` (the dose-matched floor, a specificity diagnostic) or ``none``
    (every pair gated in). A run without the selected gate's statistics has every pair
    untestable, so only direct time and the residual count; ``analyze_runs`` refuses such
    runs (``check_gate``).
    """
    if run.attribution is None:
        raise ValueError(f"{run.path}: the run was exported without attribution")
    calculator = ForkedMetricsCalculator(
        inputs.jobs,
        inputs.tenants,
        inputs.events,
        inputs.horizon_ms,
        window_ms=run.attribution.window_ms,
        gate=gate,
    )
    return calculator.evaluate(
        reference,
        run.records,
        run.observations,
        run.attribution.attributions,
        run.attribution.placebos,
        run.attribution.shakes,
        run.attribution.dose_placebos,
    )


def rebuild_inputs(run: StoredRun, data_root: Path) -> EngineInputs:
    """The run's engine inputs from its configuration and its hashed workload slice."""
    config = RunConfig.model_validate(run.configuration)
    path = data_root / config.workload_path
    if hashlib.sha256(path.read_bytes()).hexdigest() != run.inputs_sha256:
        raise ValueError(f"{run.path}: {path} is not the workload the run used")
    history = history_path(path)
    if run.history_sha256 is not None and (
        not history.is_file()
        or hashlib.sha256(history.read_bytes()).hexdigest() != run.history_sha256
    ):
        raise ValueError(f"{run.path}: {history} is not the scheduler history the run used")
    jobs = HeliosSliceAdapter.for_config(config).load(path, root_seed=config.root_seed)
    events = tuple(CurtailmentEvent(**event.model_dump()) for event in config.events)
    return build_engine_inputs(config, jobs, events)


def _shared(run: StoredRun) -> str:
    configuration = run.configuration
    shared = {name: configuration.get(name) for name in SHARED_CONFIGURATION}
    # Without events no head is deferred, so backfill behind deferred heads cannot shape
    # the zero-event schedule: one reference serves either setting.
    shared["engine"] = {
        key: value
        for key, value in (configuration.get("engine") or {}).items()
        if key != "deferred_backfill"
    }
    # EASY dispatch reads the scheduler's estimates, so they shape the zero-event schedule.
    if (configuration.get("engine") or {}).get("dispatch") == "easy":
        shared["scheduler_estimate"] = configuration["workload"]["scheduler_estimate"]
        shared["history_sha256"] = run.history_sha256
    # Recorded before the setting existed, a run has no key for it and was not shaken.
    if (configuration.get("workload") or {}).get("arrival_shake"):
        shared["arrival_shake"] = True
    return json.dumps(shared, sort_keys=True)


def find_reference(run: StoredRun, references: Iterable[StoredRun]) -> StoredRun:
    """The zero-event run of the same seed, workload and model as ``run``.

    Several candidates must agree on every observation (zero-event identity); the one with
    the smallest run ID is returned.
    """
    candidates = sorted(
        (
            reference
            for reference in references
            if not reference.configuration.get("events")
            and reference.root_seed == run.root_seed
            and reference.inputs_sha256 == run.inputs_sha256
            and _shared(reference) == _shared(run)
        ),
        key=lambda reference: reference.manifest["identity"]["run_id"],
    )
    if not candidates:
        raise ValueError(f"{run.path}: no zero-event reference for seed {run.root_seed}")
    if any(other.observations != candidates[0].observations for other in candidates[1:]):
        raise ValueError(f"{run.path}: zero-event references of seed {run.root_seed} disagree")
    return candidates[0]


def label(run: StoredRun) -> str:
    """The policy name, with eta for the scoring policy."""
    policy = run.configuration["policy"]
    if policy["name"] == "fairdr":
        return f"fairdr eta={policy['scoring']['eta']}"
    return str(policy["name"])


GATE_BRANCHES = {"shaken": "shake_k", "floor": "placebo_k", "dose": "dose_k"}
"""The exported branch count each testing gate reads; ``none`` reads none."""
GATE_STATISTICS = {"shaken": "shakes", "floor": "placebos", "dose": "dose-matched placebos"}


def check_gate(runs: Sequence[StoredRun], gate: str) -> None:
    """Refuse a testing gate for runs exported without the branches it reads.

    Without them no pair is testable, so the gate would gate out all indirect harm and the
    headline would hold direct time and the residual only. The gate ``none`` reads no
    branches and accepts every run.
    """
    if gate not in GATES:
        raise ValueError(f"Unknown gate {gate!r}; use one of {GATES}")
    if gate == "none":
        return
    missing = [
        run.path.name
        for run in runs
        if run.attribution is not None and getattr(run.attribution, GATE_BRANCHES[gate]) == 0
    ]
    if missing:
        branches = GATE_STATISTICS[gate]
        raise ValueError(
            f"{len(missing)} runs (first {missing[0]}) were exported without {branches}, so "
            f"the {gate} gate would gate out all their indirect harm; rerun them with "
            f"{branches} or use the gate none, which gates every indirect harm in"
        )


def _flatten(document: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    """Dotted paths to leaf values; strings as they are, anything else as JSON."""
    flat: dict[str, str] = {}
    for key, value in document.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value if isinstance(value, str) else json.dumps(value)
    return flat


OMITTED = _flatten(
    {
        "engine": EngineConfig().model_dump(mode="json"),
        "workload": WorkloadConfig().model_dump(mode="json"),
        "attribution": AttributionConfig().model_dump(mode="json"),
        "policy": PolicyConfig().model_dump(mode="json"),
    }
)
"""The value of every setting the run identity may leave out: the identity omits settings
at their default or without effect, which therefore count as their default."""
NOT_EXPERIMENT = ("root_seed", "sweep_sha256", "events", "policy")
"""Configuration a run's experiment does not consist of: the seed, the calendar (checked
on its own) and the policy (which the label names)."""


def _settings(run: StoredRun) -> tuple[dict[str, str], dict[str, Any]]:
    """The run's settings by dotted path, as its identity spells them (so settings without
    effect, such as the estimate rule under FIFO dispatch, never tell runs apart), and its
    canonical configuration."""
    document = json.loads(canonical_config(RunConfig.model_validate(run.configuration)))
    return {**OMITTED, **_flatten(document)}, document


def _experiment(run: StoredRun, settings: Mapping[str, str], gate: str) -> dict[str, str]:
    """Every setting of a run but its seed, calendar and policy, and under ``export.`` the
    window the exported attribution used and the branches the gate reads."""
    experiment = {
        path: value
        for path, value in settings.items()
        if path.split(".", 1)[0] not in NOT_EXPERIMENT
    }
    attribution = run.attribution
    assert attribution is not None
    experiment["export.window_ms"] = json.dumps(attribution.window_ms)
    if gate in GATE_BRANCHES:
        name = GATE_BRANCHES[gate]
        experiment[f"export.{name}"] = str(getattr(attribution, name))
    if gate == "shaken":
        experiment["export.shake_kind"] = attribution.shake_kind
    return experiment


def _differences(runs: Sequence[tuple[StoredRun, dict[str, str]]]) -> list[str]:
    """Each setting with more than one value among ``runs``, with one folder per value."""
    found = []
    for path in sorted({path for _, settings in runs for path in settings}):
        values: dict[str, str] = {}
        for run, settings in runs:
            values.setdefault(settings.get(path, "default"), run.path.name)
        if len(values) > 1:
            shown = ", ".join(f"{value} in {folder}" for value, folder in sorted(values.items()))
            found.append(f"{path} ({shown})")
    return found


def check_one_experiment(runs: Sequence[StoredRun], gate: str) -> None:
    """Refuse runs that one analysis would pool across experiments.

    The summary labels runs by policy name (and eta for FairDR), pairs every label with
    the baseline by seed and puts all comparisons into one Holm family. So the runs with
    attribution must share every other setting (engine, workload and prediction error,
    topology, power, checkpoint, horizon, the attribution window and the branches the gate
    reads), the runs of a label must share every policy setting, all runs must share the
    event times and the runs of a seed must share the targets. Runs that differ are refused
    rather than labelled apart: separate labels would still join one Holm family and be
    paired with a baseline run made under other settings.
    """
    parsed = [(run, *_settings(run)) for run in runs if run.attribution is not None]
    advice = "analyse each experiment from its own folder"
    differences = _differences(
        [(run, _experiment(run, settings, gate)) for run, settings, _ in parsed]
    )
    if differences:
        raise ValueError(
            f"Runs differ in {'; '.join(differences)}. One analysis pairs every policy with "
            f"the baseline by seed in one Holm family, so {advice}"
        )
    by_label: dict[str, list[tuple[StoredRun, dict[str, str]]]] = defaultdict(list)
    for run, settings, _ in parsed:
        policy = {path: value for path, value in settings.items() if path.startswith("policy.")}
        by_label[label(run)].append((run, policy))
    for name, policies in sorted(by_label.items()):
        differences = _differences(policies)
        if differences:
            raise ValueError(
                f"Label {name!r} covers runs with different policy settings: "
                f"{'; '.join(differences)}; {advice}"
            )
    times: dict[tuple[tuple[int, ...], ...], str] = {}
    targets: dict[int, dict[tuple[tuple[int, ...], ...], str]] = defaultdict(dict)
    for run, _, document in parsed:
        events = document["events"]  # in event-ID order
        calendar = tuple(
            (e["event_id"], e["notice_ms"], e["start_ms"], e["end_ms"]) for e in events
        )
        times.setdefault(calendar, run.path.name)
        caps = tuple((e["event_id"], e["target_w"]) for e in events)
        targets[run.root_seed].setdefault(caps, run.path.name)
    if len(times) > 1:
        folders = ", ".join(sorted(times.values()))
        raise ValueError(f"Runs have different event times ({folders}); {advice}")
    for seed, by_targets in sorted(targets.items()):
        if len(by_targets) > 1:
            folders = ", ".join(sorted(by_targets.values()))
            raise ValueError(
                f"Runs of seed {seed} have different event targets ({folders}); {advice}"
            )


@dataclass(frozen=True, slots=True)
class RunHeadline:
    """One analysed run: the stored run, its reference, gated metrics and validity."""

    run: StoredRun
    reference: StoredRun
    metrics: ForkedMetrics
    validity: Validity

    @property
    def run_id(self) -> str:
        return str(self.run.manifest["identity"]["run_id"])

    @property
    def label(self) -> str:
        return label(self.run)


def analyze_runs(
    runs: Sequence[StoredRun],
    references: Sequence[StoredRun],
    data_root: Path,
    *,
    gate: str = "shaken",
) -> tuple[RunHeadline, ...]:
    """Gated metrics for every run with attribution, in run-identity order.

    Refuses a testing gate for runs without its branches (``check_gate``) and runs of more
    than one experiment (``check_one_experiment``) before anything is evaluated.
    """
    attributed = [
        run
        for run in sorted(runs, key=lambda value: value.manifest["identity"]["run_id"])
        if run.attribution is not None
    ]
    check_gate(attributed, gate)
    check_one_experiment(attributed, gate)
    analysed: list[RunHeadline] = []
    for run in attributed:
        inputs = rebuild_inputs(run, data_root)
        reference = find_reference(run, references)
        metrics = gated_metrics(inputs, reference.observations, run, gate=gate)
        check = validity(inputs.jobs, run.records, run.observations, inputs.horizon_ms)
        analysed.append(RunHeadline(run, reference, metrics, check))
    if not analysed:
        raise ValueError("No stored run has forked attribution")
    return tuple(analysed)


def load_folder(path: Path) -> tuple[StoredRun, ...]:
    """One run folder, or every run folder directly under ``path``."""
    if (path / "manifest.json").is_file():
        return (load_run(path),)
    return load_runs(path)


# --- Output ------------------------------------------------------------------------------


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    return str(value)


def _decimal(value: Fraction | float | None, places: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{places}f}"


RUN_COLUMNS = (
    "run_id",
    "folder",
    "label",
    "root_seed",
    "reference_run_id",
    "valid",
    "cap_violations",
    "window_ms",
    "placebo_k",
    "shake_k",
    "dose_k",
    "gate",
    "worst_tenant",
    "M1",
    "M2",
    "M3_gini",
    "M3_clipped",
    "jain",
    "jain_total",
    "M4_p95",
    "M4_affected_share",
    "M4_p95_affected",
    "M5_useful_gpu_h",
    "M5_ratio",
    "M6_wasted_gpu_h",
    "gq_jain",
    "pairs",
    "testable",
    "gated_in",
    "gated_out_share",
    "harmed_pairs",
    "dose_gated_in",
)


def _gating(headline: RunHeadline) -> Sequence[Gating]:
    """The tests of the gate the metrics used: under ``none``, every pair untested."""
    metrics = headline.metrics
    if metrics.gate == "none":
        return ungated_pairs(metrics.tests)
    return {"shaken": metrics.shaken, "floor": metrics.tests, "dose": metrics.dose}[metrics.gate]


def _dose_counts(headline: RunHeadline) -> tuple[int, int]:
    """Pairs with nonzero indirect harm, and how many of them the dose-matched floor keeps."""
    harmed = [test for test in headline.metrics.dose if test.indirect_gpu_ms != 0]
    return len(harmed), sum(test.gated_in for test in harmed)


def run_row(headline: RunHeadline) -> dict[str, str]:
    run = headline.metrics.run
    tests = _gating(headline)
    attribution = headline.run.attribution
    assert attribution is not None
    values: dict[str, object] = {
        "run_id": headline.run_id,
        "folder": headline.run.path.name,
        "label": headline.label,
        "root_seed": headline.run.root_seed,
        "reference_run_id": headline.reference.manifest["identity"]["run_id"],
        "valid": headline.validity.valid,
        "cap_violations": headline.validity.violation_count,
        "window_ms": attribution.window_ms,
        "placebo_k": attribution.placebo_k,
        "shake_k": attribution.shake_k,
        "dose_k": attribution.dose_k,
        "gate": headline.metrics.gate,
        "worst_tenant": run.worst_tenant,
        "M1": run.worst_slowdown,
        "M2": run.mean_slowdown,
        "M3_gini": run.gini,
        "M3_clipped": run.clipped_tenants,
        "jain": run.jain,
        "jain_total": run.jain_total,
        "M4_p95": run.p95_slowdown,
        "M4_affected_share": run.affected_share,
        "M4_p95_affected": run.p95_affected_slowdown,
        "M5_useful_gpu_h": Fraction(run.useful_gpu_ms, GPU_HOUR_MS),
        "M5_ratio": run.useful_ratio,
        "M6_wasted_gpu_h": run.wasted_gpu_hours,
        "gq_jain": run.gq_jain,
        "pairs": len(tests),
        "testable": sum(test.testable for test in tests),
        "gated_in": sum(test.gated_in for test in tests),
        "gated_out_share": headline.metrics.gated_out_share,
        "harmed_pairs": _dose_counts(headline)[0],
        "dose_gated_in": _dose_counts(headline)[1],
    }
    return {name: _text(values[name]) for name in RUN_COLUMNS}


TENANT_COLUMNS = (
    "run_id",
    "gate",
    "tenant",
    "attributed_slowdown",
    "attributed_gpu_per_quota_ms",
    "direct_per_quota_ms",
    "ledger_debt_ms",
    "direct_share",
    "bsd_mean",
    "bsd_p95",
    "fair_share_slowdown",
)


def tenant_rows(headline: RunHeadline) -> list[dict[str, str]]:
    run = headline.metrics.run
    return [
        {
            "run_id": headline.run_id,
            "gate": headline.metrics.gate,
            "tenant": tenant,
            "attributed_slowdown": _text(run.tenant_slowdown[tenant]),
            "attributed_gpu_per_quota_ms": _text(run.attributed_gpu_per_quota_ms[tenant]),
            "direct_per_quota_ms": _text(run.direct_per_quota_ms[tenant]),
            "ledger_debt_ms": _text(run.ledger_debt_ms[tenant]),
            "direct_share": _text(run.direct_share[tenant]),
            "bsd_mean": _text(run.tenant_bsd_mean[tenant]),
            "bsd_p95": _text(run.tenant_bsd_p95[tenant]),
            "fair_share_slowdown": _text(run.tenant_fair_share_slowdown[tenant]),
        }
        for tenant in run.tenant_slowdown
    ]


TEST_COLUMNS = (
    "run_id",
    "event_id",
    "tenant",
    "indirect_gpu_ms",
    "placebo_count",
    "floor_gpu_ms",
    "p_value",
    "percentile_rank",
    "testable",
    "gated_in",
    "shake_count",
    "same_sign",
    "sign_p",
    "shaken_testable",
    "shaken_gated_in",
    "dose_hold_ms",
    "dose_count",
    "dose_floor_gpu_ms",
    "dose_p_value",
    "dose_testable",
    "dose_gated_in",
)
DOSE_CELLS = TEST_COLUMNS[-6:]


def placebo_test_rows(headline: RunHeadline) -> list[dict[str, str]]:
    """All tests per event and tenant: the 1 s floor, the shaken and the dose columns."""
    shaken = {(test.event_id, test.tenant): test for test in headline.metrics.shaken}
    dose = {(test.event_id, test.tenant): test for test in headline.metrics.dose}
    return [
        {
            "run_id": headline.run_id,
            "event_id": _text(test.event_id),
            "tenant": test.tenant,
            "indirect_gpu_ms": _text(test.indirect_gpu_ms),
            "placebo_count": _text(test.placebo_count),
            "floor_gpu_ms": _text(test.floor_gpu_ms),
            "p_value": _text(test.p_value),
            "percentile_rank": _text(test.percentile_rank),
            "testable": _text(test.testable),
            "gated_in": _text(test.gated_in),
            **_shaken_cells(shaken.get((test.event_id, test.tenant))),
            **_dose_cells(dose.get((test.event_id, test.tenant))),
        }
        for test in headline.metrics.tests
    ]


def _dose_cells(test: DoseTest | None) -> dict[str, str]:
    if test is None:
        return dict.fromkeys(DOSE_CELLS, "")
    values = (
        test.hold_ms,
        test.placebo_count,
        test.floor_gpu_ms,
        test.p_value,
        test.testable,
        test.gated_in,
    )
    return {name: _text(value) for name, value in zip(DOSE_CELLS, values, strict=True)}


def _shaken_cells(test: ShakenTest | None) -> dict[str, str]:
    if test is None:
        return dict.fromkeys(
            ("shake_count", "same_sign", "sign_p", "shaken_testable", "shaken_gated_in"), ""
        )
    return {
        "shake_count": _text(test.shake_count),
        "same_sign": _text(test.same_sign),
        "sign_p": _text(test.p_value),
        "shaken_testable": _text(test.testable),
        "shaken_gated_in": _text(test.gated_in),
    }


def _write_csv(path: Path, columns: Sequence[str], rows: Iterable[dict[str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _key(name: str) -> str:
    """A label as a draw-key entity: characters other than letters, digits and ``_.:-``
    become ``_``."""
    return re.sub(r"[^A-Za-z0-9_.:-]", "_", name)


def summarize(
    headlines: Sequence[RunHeadline],
    *,
    baseline: str = "throughput-greedy",
    analysis_seed: int = 0,
    flips: int = FLIPS,
    resamples: int = RESAMPLES_95,
    adjusted_resamples: int = RESAMPLES_ADJUSTED,
) -> dict[str, Any]:
    """Per-label seed means and each label's paired M1 comparison against ``baseline``.

    The comparisons form one family: each gets the sign-flip permutation test with Holm's
    adjustment over the family, t, BCa and bootstrap-t intervals (also at the adjusted
    level), and the Wilcoxon signed-rank test; a label tied with the baseline in every
    seed is reported as identical and not tested. The headlines must share one gate and
    one experiment (``check_one_experiment``).
    """
    gates = sorted({headline.metrics.gate for headline in headlines})
    if len(gates) > 1:
        raise ValueError(f"Headlines mix the gates {', '.join(gates)}; summarize one gate")
    gate = gates[0] if gates else "shaken"
    check_one_experiment([headline.run for headline in headlines], gate)
    by_label: dict[str, list[RunHeadline]] = defaultdict(list)
    for headline in headlines:
        by_label[headline.label].append(headline)
    labels: dict[str, Any] = {}
    for name, items in sorted(by_label.items()):
        seeds = [item.run.root_seed for item in items]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"Label {name!r} has more than one run for a seed")
        runs = [item.metrics.run for item in items]
        tenants = sorted(runs[0].tenant_slowdown, key=lambda tenant: tenant.encode("utf-8"))
        jains = [run.jain for run in runs if run.jain is not None]
        labels[name] = {
            "runs": len(items),
            "invalid": sum(not item.validity.valid for item in items),
            "mean_M1": sum((run.worst_slowdown for run in runs), Fraction(0)) / len(runs),
            "mean_M2": sum((run.mean_slowdown for run in runs), Fraction(0)) / len(runs),
            "mean_jain": sum(jains, Fraction(0)) / len(jains) if jains else None,
            "jain_defined": len(jains),
            "pairs": sum(len(_gating(item)) for item in items),
            "testable": sum(sum(t.testable for t in _gating(item)) for item in items),
            "gated_in": sum(sum(t.gated_in for t in _gating(item)) for item in items),
            "harmed": sum(_dose_counts(item)[0] for item in items),
            "dose_gated_in": sum(_dose_counts(item)[1] for item in items),
            "mean_x": {
                tenant: sum((run.tenant_slowdown[tenant] for run in runs), Fraction(0)) / len(runs)
                for tenant in tenants
            },
        }
    family: dict[str, list[Fraction]] = {}
    names: dict[str, str] = {}
    reference = {item.run.root_seed: item for item in by_label.get(baseline, [])}
    for name, items in sorted(by_label.items()):
        if name == baseline:
            continue
        paired = sorted((item.run.root_seed, item.metrics.run.worst_slowdown) for item in items)
        diffs = [
            reference[seed].metrics.run.worst_slowdown - value
            for seed, value in paired
            if seed in reference
        ]
        if len(diffs) < 2:
            continue
        comparison_id = f"headline.M1.{_key(baseline)}-{_key(name)}"
        family[comparison_id] = diffs
        names[comparison_id] = name
    results = compare_family(
        family,
        analysis_seed=analysis_seed,
        flips=flips,
        resamples=resamples,
        adjusted_resamples=adjusted_resamples,
    )
    comparisons = {names[key]: result for key, result in results.items()}
    return {"gate": gate, "baseline": baseline, "labels": labels, "paired_M1": comparisons}


GATE_TEXT = {
    "shaken": "indirect harm when its shaken-pair sign test gates it in",
    "floor": "indirect harm when it clears its 1 s placebo floor",
    "dose": "indirect harm when it clears its dose-matched placebo floor",
    "none": "all indirect harm, untested (A* = A + R)",
}


def markdown(summary: dict[str, Any]) -> str:
    gate = summary["gate"]
    lines = [
        f"# {'Ungated' if gate == 'none' else 'Gated'} headline metrics (gate: {gate})",
        "",
        f"Headline per job and event: direct time plus residual plus {GATE_TEXT[gate]}. "
        "Means over seeds.",
        "",
        "| Policy | Runs | Invalid | Mean M1 | Mean M2 | Mean Jain (defined) "
        "| Gated in / testable / pairs | Dose floor keeps / harmed |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, row in summary["labels"].items():
        lines.append(
            f"| {name} | {row['runs']} | {row['invalid']} | {_decimal(row['mean_M1'])} "
            f"| {_decimal(row['mean_M2'])} | {_decimal(row['mean_jain'])} ({row['jain_defined']}) "
            f"| {row['gated_in']} / {row['testable']} / {row['pairs']} "
            f"| {row['dose_gated_in']} / {row['harmed']} |"
        )
    tenants = sorted(
        {tenant for row in summary["labels"].values() for tenant in row["mean_x"]},
        key=lambda tenant: tenant.encode("utf-8"),
    )
    lines += ["", "| Policy | " + " | ".join(tenants) + " |", "|---|" + "---|" * len(tenants)]
    for name, row in summary["labels"].items():
        cells = " | ".join(_decimal(row["mean_x"].get(tenant)) for tenant in tenants)
        lines.append(f"| {name} | {cells} |")
    if summary["paired_M1"]:
        lines += [
            "",
            f"Paired M1, {summary['baseline']} minus each policy, one family with Holm's "
            "adjustment:",
            "",
            "| Policy | Seeds | Mean difference | + / - / 0 | Permutation p | Holm p "
            "| t 95% | BCa 95% | Bootstrap-t 95% | BCa adjusted | Wilcoxon p | Hodges-Lehmann |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, row in summary["paired_M1"].items():
            lines.append(_comparison_row(name, row))
    return "\n".join(lines) + "\n"


def _bounds(lower: float | None, upper: float | None) -> str:
    if lower is None or upper is None:
        return "undefined"
    return f"[{lower:.4f}, {upper:.4f}]"


def _comparison_row(name: str, row: PairedComparison) -> str:
    counts = f"{row.positive} / {row.negative} / {row.zeros}"
    head = f"| {name} | {row.n} | {_decimal(row.estimate)} | {counts} "
    if row.identical or row.permutation is None or row.wilcoxon is None:
        return head + "| identical | | | | | | | |"
    t, bca, boot_t = row.intervals
    adjusted = _bounds(row.adjusted[1].lower, row.adjusted[1].upper) if row.adjusted else "n/a"
    return (
        head
        + f"| {float(row.permutation.p_value):.5f} | {_decimal(row.holm_p, 5)} "
        + f"| {_bounds(t.lower, t.upper)} | {_bounds(bca.lower, bca.upper)} "
        + f"| {_bounds(boot_t.lower, boot_t.upper)} | {adjusted} "
        + f"| {row.wilcoxon.p_value:.5f} | {_decimal(row.wilcoxon.hodges_lehmann)} |"
    )


def _json(value: Any) -> Any:
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    if hasattr(value, "__dataclass_fields__"):
        return {name: _json(getattr(value, name)) for name in value.__dataclass_fields__}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def write_headline(
    headlines: Sequence[RunHeadline], out: Path, *, baseline: str = "throughput-greedy"
) -> dict[str, Any]:
    """Write runs.csv, tenants.csv, tests.csv, summary.json and summary.md to a new folder."""
    out.mkdir(parents=True, exist_ok=False)
    _write_csv(out / "runs.csv", RUN_COLUMNS, (run_row(item) for item in headlines))
    _write_csv(
        out / "tenants.csv",
        TENANT_COLUMNS,
        (row for item in headlines for row in tenant_rows(item)),
    )
    _write_csv(
        out / "tests.csv",
        TEST_COLUMNS,
        (row for item in headlines for row in placebo_test_rows(item)),
    )
    summary = summarize(headlines, baseline=baseline)
    document = {
        **summary,
        "runs": {
            item.run_id: {"folder": item.run.path.name, "reference": item.reference.path.name}
            for item in headlines
        },
    }
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(_json(document), sort_keys=True, indent=2) + "\n")
    with (out / "summary.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown(summary))
    return summary
