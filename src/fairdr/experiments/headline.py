"""Gated headline metrics of exported runs with forked attribution.

For each exported run with attribution, the run's inputs are rebuilt from its manifest and
its hashed workload slice, the zero-event reference of the same seed and model is found
among stored runs, and the gated metrics are evaluated: ``A*(j,e) = Ddir + R + G * I`` per
job and event, with ``G`` from the placebo test of each (tenant, event). The window and
the number of placebo branches come from the run's own manifest.

The gate ``none`` sets ``G = 1`` for every pair (``A* = A + R``), for runs exported with
the counterfactual branch only. A testing gate refuses runs exported without its
statistics, since it would gate out all their indirect harm.

Every slowdown divides by ``max(R_j, tau)``. The floor ``tau`` is chosen at analysis time
and defaults to the floor the runs were configured with (``slowdown_floor_ms``); a
different ``tau`` changes only the metrics, never how the policies scored. Each run also
reports the share of M1 that its worst tenant's jobs shorter than ``tau`` contribute
(``short_job_share``).

One analysis is one experiment: runs are labelled by policy (and eta for FairDR) and every
label is paired with the baseline by seed. The M1 comparisons form the primary Holm family;
each of M2 to M6, Jain, the tenant fair-share slowdown and the worst fair-share slowdown
forms a family of its own, reported for reading. Runs that differ in any other setting are
therefore refused (``check_one_experiment``), never pooled.

``analyze_folder`` analyses run folders in memory bounded by one run and its reference per
worker: the checks read manifests only, each zero-event reference's observations are read
once for all the runs of its seed, and a run's records are released once its headline is
computed.
"""

import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.config import AttributionConfig, EngineConfig, PolicyConfig, RunConfig, WorkloadConfig
from fairdr.core.engine import EngineInputs
from fairdr.experiments.identity import canonical_config
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.metrics.core import TAU_MS, RunMetrics, Validity, isolated_runtime_ms, validity
from fairdr.metrics.forked import ForkedMetrics, ForkedMetricsCalculator
from fairdr.metrics.inference import (
    FLIPS,
    RESAMPLES_95,
    RESAMPLES_ADJUSTED,
    Interval,
    PairedComparison,
    compare_family,
)
from fairdr.metrics.placebo import GATES, DoseTest, Gating, ShakenTest, ungated_pairs
from fairdr.metrics.stored import (
    RunManifest,
    StoredRun,
    load_manifest,
    load_observations,
    load_run,
    load_runs,
)
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobObservation
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import history_path

SHARED_CONFIGURATION = ("topology", "power", "checkpoint", "engine", "horizon_ms", "workload_path")
"""Configuration a run and its zero-event reference must share. Policy, calendar, the
prediction scenario and ``engine.deferred_backfill`` may differ: without events no policy
acts, predictions are unused and no head is deferred. Arrival shaking moves the arrivals,
so a shaken run also needs a shaken reference."""
GPU_HOUR_MS = 3_600_000
type Exported = StoredRun | RunManifest
"""A run as loaded or its manifest alone: either can be checked, labelled and matched."""


def gated_metrics(
    inputs: EngineInputs,
    reference: Sequence[JobObservation],
    run: StoredRun,
    *,
    gate: str = "shaken",
    tau_ms: int = TAU_MS,
) -> ForkedMetrics:
    """The gated metrics of one stored run with attribution, against its reference.

    ``gate`` is ``shaken`` (the shaken-pair sign test, default), ``floor`` (the 1 s
    placebo floor), ``dose`` (the dose-matched floor, a specificity diagnostic) or ``none``
    (every pair gated in). A run without the selected gate's statistics has every pair
    untestable, so only direct time and the residual count; ``analyze_runs`` refuses such
    runs (``check_gate``). ``tau_ms`` is the floor of every slowdown.
    """
    if run.attribution is None:
        raise ValueError(f"{run.path}: the run was exported without attribution")
    calculator = ForkedMetricsCalculator(
        inputs.jobs,
        inputs.tenants,
        inputs.events,
        inputs.horizon_ms,
        window_ms=run.attribution.window_ms,
        tau_ms=tau_ms,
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


def rebuild_inputs(run: Exported, data_root: Path) -> EngineInputs:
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


def _shared(run: Exported) -> str:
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


def _run_id(run: Exported) -> str:
    return run.manifest["identity"]["run_id"]


def _match(run: Exported) -> tuple[int, str, str]:
    """What a run and its zero-event reference share: seed, workload and model."""
    return run.root_seed, run.inputs_sha256, _shared(run)


def _zero_event(run: Exported) -> bool:
    return not run.configuration.get("events")


def _no_reference(run: Exported) -> ValueError:
    return ValueError(f"{run.path}: no zero-event reference for seed {run.root_seed}")


def _disagree(run: Exported) -> ValueError:
    return ValueError(f"{run.path}: zero-event references of seed {run.root_seed} disagree")


def find_reference(run: Exported, references: Iterable[StoredRun]) -> StoredRun:
    """The zero-event run of the same seed, workload and model as ``run``.

    Several candidates must agree on every observation (zero-event identity); the one with
    the smallest run ID is returned.
    """
    key = _match(run)
    candidates = sorted(
        (
            reference
            for reference in references
            if _zero_event(reference) and _match(reference) == key
        ),
        key=_run_id,
    )
    if not candidates:
        raise _no_reference(run)
    if any(other.observations != candidates[0].observations for other in candidates[1:]):
        raise _disagree(run)
    return candidates[0]


def label(run: Exported) -> str:
    """The policy name, with eta for the scoring policy."""
    policy = run.configuration["policy"]
    if policy["name"] == "fairdr":
        return f"fairdr eta={policy['scoring']['eta']}"
    return str(policy["name"])


GATE_BRANCHES = {"shaken": "shake_k", "floor": "placebo_k", "dose": "dose_k"}
"""The exported branch count each testing gate reads; ``none`` reads none."""
GATE_STATISTICS = {"shaken": "shakes", "floor": "placebos", "dose": "dose-matched placebos"}


def check_gate(runs: Sequence[Exported], gate: str) -> None:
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


def _settings(run: Exported) -> tuple[dict[str, str], dict[str, Any]]:
    """The run's settings by dotted path, as its identity spells them (so settings without
    effect, such as the estimate rule under FIFO dispatch, never tell runs apart), and its
    canonical configuration."""
    document = json.loads(canonical_config(RunConfig.model_validate(run.configuration)))
    return {**OMITTED, **_flatten(document)}, document


def _experiment(run: Exported, settings: Mapping[str, str], gate: str) -> dict[str, str]:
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


def _differences(runs: Sequence[tuple[Exported, dict[str, str]]]) -> list[str]:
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


def check_one_experiment(runs: Sequence[Exported], gate: str) -> None:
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
    by_label: dict[str, list[tuple[Exported, dict[str, str]]]] = defaultdict(list)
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
class ShortJobShare:
    """How much of M1 the worst tenant's short jobs carry.

    For the worst tenant ``u*`` (M1's tenant) with exposure set ``E_u*``, each job
    ``j`` in ``E_u*`` contributes ``AS_j / |E_u*|`` to ``x_u* = M1``. A job is short when
    its isolated runtime is below the floor, ``R_j < tau``, so that its slowdown divides by
    ``tau`` rather than by ``R_j``. ``share`` is the sum of the short jobs' contributions
    divided by ``x_u*``, which equals ``sum over short j in E_u* of AS_j`` over
    ``sum over j in E_u* of AS_j``. It is undefined (``None``) when ``x_u* = 0``, which
    includes an empty exposure set. ``AS_j`` can be negative, so the share can lie outside
    [0, 1]. ``exposed_jobs`` is ``|E_u*|`` and ``short_jobs`` counts the short jobs in it.
    """

    tenant: str
    exposed_jobs: int
    short_jobs: int
    share: Fraction | None


def short_job_share(jobs: Iterable[JobSpec], metrics: RunMetrics, tau_ms: int) -> ShortJobShare:
    """The share of M1 contributed by the worst tenant's jobs with ``R_j < tau_ms``.

    ``metrics`` must have been computed with the same ``tau_ms``; see ``ShortJobShare``.
    """
    specs = {job.job_id: job for job in jobs}
    tenant = metrics.worst_tenant
    members = [job_id for job_id in metrics.exposure if specs[job_id].tenant == tenant]
    short = [job_id for job_id in members if isolated_runtime_ms(specs[job_id]) < tau_ms]
    worst = metrics.tenant_slowdown[tenant]
    share = None
    if worst != 0:
        carried = sum((metrics.attributed_slowdown[job_id] for job_id in short), Fraction(0))
        share = carried / len(members) / worst
    return ShortJobShare(tenant, len(members), len(short), share)


@dataclass(frozen=True, slots=True)
class RunHeadline:
    """One analysed run: the manifests of the run and its reference, gated metrics and
    validity, the slowdown floor the metrics used and the short-job share of M1 at that
    floor. Every output is written from these alone; the run's records are not kept."""

    run: RunManifest
    reference: RunManifest
    metrics: ForkedMetrics
    validity: Validity
    tau_ms: int
    short: ShortJobShare

    @property
    def run_id(self) -> str:
        return str(self.run.manifest["identity"]["run_id"])

    @property
    def label(self) -> str:
        return label(self.run)


@dataclass(frozen=True, slots=True)
class TableRun:
    """The run metrics a summary reads, as ``runs.csv`` and ``tenants.csv`` record them."""

    worst_slowdown: Fraction
    mean_slowdown: Fraction
    gini: Fraction
    p95_slowdown: Fraction | None
    useful_gpu_ms: int
    wasted_gpu_hours: Fraction
    jain: Fraction | None
    worst_fair_share_slowdown: Fraction | None
    tenant_slowdown: dict[str, Fraction]
    tenant_fair_share_slowdown: dict[str, Fraction | None]


@dataclass(frozen=True, slots=True)
class TableMetrics:
    gate: str
    run: TableRun


@dataclass(frozen=True, slots=True)
class TableValidity:
    valid: bool


@dataclass(frozen=True, slots=True)
class TableHeadline:
    """One analysed run read back from an analysis folder's tables: what ``summarize``
    reads from a ``RunHeadline``, with the gate counts as ``runs.csv`` records them
    (pairs, testable, gated in, harmed pairs, kept by the dose floor)."""

    run: RunManifest
    reference: RunManifest
    metrics: TableMetrics
    validity: TableValidity
    tau_ms: int
    short: ShortJobShare
    counts: tuple[int, int, int, int, int]

    @property
    def run_id(self) -> str:
        return str(self.run.manifest["identity"]["run_id"])

    @property
    def label(self) -> str:
        return label(self.run)


def configured_floor(runs: Sequence[Exported]) -> int:
    """The slowdown floor ``policy.scoring.slowdown_floor_ms`` the runs were configured with.

    One analysis has one floor, so runs configured with different floors are refused.
    """
    floors: dict[int, str] = {}
    for run in runs:
        config = RunConfig.model_validate(run.configuration)
        floors.setdefault(config.policy.scoring.slowdown_floor_ms, run.path.name)
    if not floors:
        raise ValueError("No run to read a slowdown floor from")
    if len(floors) > 1:
        shown = ", ".join(f"{floor} ms in {folder}" for floor, folder in sorted(floors.items()))
        raise ValueError(
            f"Runs are configured with different slowdown floors ({shown}); choose one tau "
            "for the analysis (--tau-ms)"
        )
    (floor,) = floors
    return floor


def _checked[R: (StoredRun, RunManifest)](
    runs: Sequence[R], gate: str, tau_ms: int | None
) -> tuple[list[R], int]:
    """The runs with attribution in run-identity order and the analysis's floor, after the
    checks that refuse an analysis before anything is evaluated."""
    if tau_ms is not None and (type(tau_ms) is not int or tau_ms <= 0):
        raise ValueError("The slowdown floor tau must be a positive whole number of ms")
    attributed = [run for run in sorted(runs, key=_run_id) if run.attribution is not None]
    if not attributed:
        raise ValueError("No stored run has forked attribution")
    check_gate(attributed, gate)
    check_one_experiment(attributed, gate)
    return attributed, configured_floor(attributed) if tau_ms is None else tau_ms


def _headline(
    run: StoredRun,
    inputs: EngineInputs,
    reference: RunManifest,
    observations: Sequence[JobObservation],
    gate: str,
    tau_ms: int,
) -> RunHeadline:
    """One run's headline against the observations of its reference."""
    metrics = gated_metrics(inputs, observations, run, gate=gate, tau_ms=tau_ms)
    check = validity(inputs.jobs, run.records, run.observations, inputs.horizon_ms)
    short = short_job_share(inputs.jobs, metrics.run, tau_ms)
    return RunHeadline(RunManifest.of(run), reference, metrics, check, tau_ms, short)


def analyze_runs(
    runs: Sequence[StoredRun],
    references: Sequence[StoredRun],
    data_root: Path,
    *,
    gate: str = "shaken",
    tau_ms: int | None = None,
) -> tuple[RunHeadline, ...]:
    """Gated metrics for every run with attribution, in run-identity order.

    ``tau_ms`` is the floor of every slowdown-based metric: ``AS_j`` and ``x_u``, M1 to M4,
    Jain, the bounded and fair-share slowdowns and the short-job share. ``None`` (default)
    takes the floor the runs were configured with (``configured_floor``). It acts at
    analysis time only: the runs were scored by their policies with their configured floor.

    Refuses a testing gate for runs without its branches (``check_gate``) and runs of more
    than one experiment (``check_one_experiment``) before anything is evaluated.
    ``analyze_folder`` gives the same headlines from folders without holding every run.
    """
    attributed, tau = _checked(runs, gate, tau_ms)
    analysed: list[RunHeadline] = []
    for run in attributed:
        inputs = rebuild_inputs(run, data_root)
        reference = find_reference(run, references)
        matched = RunManifest.of(reference)
        analysed.append(_headline(run, inputs, matched, reference.observations, gate, tau))
    return tuple(analysed)


def without_job_maps(metrics: ForkedMetrics) -> ForkedMetrics:
    """The metrics with the run's per-job maps and job lists emptied.

    No output reads them, and kept for every run of a folder they would grow with the
    number of runs times the number of jobs. Per-tenant and per-run values and every test
    stay as they are.
    """
    run = replace(
        metrics.run,
        exposure=(),
        censored=(),
        delay_ms={},
        attributed_slowdown={},
        bounded_slowdown={},
        fair_share_ideal_ms={},
        fair_share_slowdown={},
    )
    return replace(metrics, run=run)


@dataclass(frozen=True, slots=True)
class _Share:
    """The runs one zero-event reference serves, each with its place in run-identity order,
    the candidate references by run ID, and the analysis's settings."""

    runs: tuple[tuple[int, RunManifest], ...]
    candidates: tuple[RunManifest, ...]
    data_root: Path
    gate: str
    tau_ms: int


def _analyze_share(share: _Share) -> list[tuple[int, RunHeadline]]:
    """The headlines of the runs one reference serves, reading the reference's observations
    once and holding one run at a time."""
    reference, *others = share.candidates
    observations = load_observations(reference.path)
    for other in others:
        if load_observations(other.path) != observations:
            raise _disagree(share.runs[0][1])
    found: list[tuple[int, RunHeadline]] = []
    for index, manifest in share.runs:
        run = load_run(manifest.path)
        inputs = rebuild_inputs(run, share.data_root)
        headline = _headline(run, inputs, reference, observations, share.gate, share.tau_ms)
        del run, inputs
        found.append((index, replace(headline, metrics=without_job_maps(headline.metrics))))
    return found


def analyze_folder(
    results: Path,
    references: Path | None,
    data_root: Path,
    *,
    gate: str = "shaken",
    tau_ms: int | None = None,
    workers: int = 1,
) -> tuple[RunHeadline, ...]:
    """``analyze_runs`` on a run folder or a folder of run folders, with the zero-event
    references read from ``references`` (default: ``results``).

    The checks read every manifest and nothing else. The runs are then grouped by the
    reference they are matched with, by seed and configuration as ``find_reference``
    matches; each group reads its candidate references' observations once, then one run
    at a time, and keeps only that run's headline. With ``workers`` above 1, groups are
    analysed in that many processes. The headlines are those of ``analyze_runs`` in the
    same order, with the per-job maps emptied (``without_job_maps``), so every output is
    the same.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("The number of workers must be a positive whole number")
    runs = load_manifests(results)
    pool = runs if references is None else load_manifests(references)
    attributed, tau = _checked(runs, gate, tau_ms)
    zero_event: dict[tuple[int, str, str], list[RunManifest]] = defaultdict(list)
    for reference in sorted(pool, key=_run_id):
        if _zero_event(reference):
            zero_event[_match(reference)].append(reference)
    served: dict[tuple[int, str, str], list[tuple[int, RunManifest]]] = defaultdict(list)
    for index, run in enumerate(attributed):
        key = _match(run)
        if key not in zero_event:
            raise _no_reference(run)
        served[key].append((index, run))
    shares = [
        _Share(tuple(members), tuple(zero_event[key]), data_root, gate, tau)
        for key, members in served.items()
    ]
    if workers == 1 or len(shares) == 1:
        found = [item for share in shares for item in _analyze_share(share)]
    else:
        with ProcessPoolExecutor(min(workers, len(shares))) as executor:
            found = [item for items in executor.map(_analyze_share, shares) for item in items]
    return tuple(headline for _, headline in sorted(found, key=lambda item: item[0]))


def load_folder(path: Path) -> tuple[StoredRun, ...]:
    """One run folder, or every run folder directly under ``path``."""
    if (path / "manifest.json").is_file():
        return (load_run(path),)
    return load_runs(path)


def load_manifests(path: Path) -> tuple[RunManifest, ...]:
    """The manifests of the runs ``load_folder`` would load, without their records."""
    if (path / "manifest.json").is_file():
        return (load_manifest(path),)
    return tuple(
        load_manifest(folder)
        for folder in sorted(path.iterdir())
        if folder.is_dir() and not folder.name.startswith(".")
    )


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
    "tau_ms",
    "worst_tenant",
    "worst_exposed_jobs",
    "M1",
    "M1_short_jobs",
    "M1_short_share",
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
    "worst_fair_share_slowdown",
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


def _summary_counts(headline: "RunHeadline | TableHeadline") -> tuple[int, int, int, int, int]:
    """Pairs, testable pairs, pairs gated in, harmed pairs and pairs the dose floor keeps,
    as ``run_row`` writes them."""
    if isinstance(headline, TableHeadline):
        return headline.counts
    tests = _gating(headline)
    harmed, kept = _dose_counts(headline)
    return (
        len(tests),
        sum(test.testable for test in tests),
        sum(test.gated_in for test in tests),
        harmed,
        kept,
    )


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
        "tau_ms": headline.tau_ms,
        "worst_tenant": run.worst_tenant,
        "worst_exposed_jobs": headline.short.exposed_jobs,
        "M1": run.worst_slowdown,
        "M1_short_jobs": headline.short.short_jobs,
        "M1_short_share": headline.short.share,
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
        "worst_fair_share_slowdown": run.worst_fair_share_slowdown,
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
    "tau_ms",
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
            "tau_ms": _text(headline.tau_ms),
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
    "tau_ms",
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
    """All tests per event and tenant: the 1 s floor, the shaken and the dose columns.

    The tests do not depend on the slowdown floor; ``tau_ms`` records the analysis's."""
    shaken = {(test.event_id, test.tenant): test for test in headline.metrics.shaken}
    dose = {(test.event_id, test.tenant): test for test in headline.metrics.dose}
    return [
        {
            "run_id": headline.run_id,
            "tau_ms": _text(headline.tau_ms),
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


PRIMARY_METRIC = "M1"
PAIRED_METRICS: dict[str, tuple[str, Callable[[RunMetrics], Fraction | None]]] = {
    "M1": ("worst-tenant attributed slowdown", lambda run: run.worst_slowdown),
    "M2": ("mean attributed slowdown", lambda run: run.mean_slowdown),
    "M3": ("corrected Gini of the clipped tenant slowdowns", lambda run: run.gini),
    "M4": ("nearest-rank p95 per-job attributed slowdown", lambda run: run.p95_slowdown),
    "M5": ("useful work in GPU-hours", lambda run: Fraction(run.useful_gpu_ms, GPU_HOUR_MS)),
    "M6": ("wasted GPU-hours", lambda run: run.wasted_gpu_hours),
    "Jain": ("Jain's index of the clipped tenant slowdowns", lambda run: run.jain),
    "worst_rho": ("worst per-job fair-share slowdown", lambda run: run.worst_fair_share_slowdown),
}
"""Each metric paired with the baseline, and the per-run value its comparisons read. A value
the metrics leave undefined (M4 without an exposed job, Jain below its minimum total, the
fair-share slowdowns without one) drops that seed from the metric's comparisons."""
TENANT_METRICS: dict[str, tuple[str, Callable[[RunMetrics], Mapping[str, Fraction | None]]]] = {
    "rho_u": ("tenant fair-share slowdown", lambda run: run.tenant_fair_share_slowdown),
}
"""Metrics with one value per tenant: each (label, tenant) pair is a member of the family."""
SECONDARY_METRICS = ("M2", "M3", "M4", "M5", "M6", "Jain", "rho_u", "worst_rho")
"""The secondary families, in the order they are reported; M1 is the primary family."""


def _per_tenant(metric: str, run: RunMetrics) -> dict[str | None, Fraction | None]:
    """The run's values of ``metric`` by tenant, or under ``None`` for a per-run metric."""
    if metric in TENANT_METRICS:
        values = TENANT_METRICS[metric][1](run)
        return {tenant: values[tenant] for tenant in sorted(values, key=str.encode)}
    return {None: PAIRED_METRICS[metric][1](run)}


def _compare(
    by_label: Mapping[str, Sequence[RunHeadline]],
    metric: str,
    *,
    baseline: str,
    analysis_seed: int,
    flips: int,
    resamples: int,
    adjusted_resamples: int,
) -> dict[tuple[str, str | None], PairedComparison]:
    """The family of ``metric``, keyed by label and tenant (``None`` for a per-run metric)."""
    control: dict[tuple[int, str | None], Fraction | None] = {}
    for item in by_label.get(baseline, ()):
        for tenant, value in _per_tenant(metric, item.metrics.run).items():
            control[item.run.root_seed, tenant] = value
    diffs: dict[tuple[str, str | None], list[Fraction]] = {}
    for name, items in sorted(by_label.items()):
        if name == baseline:
            continue
        for item in sorted(items, key=lambda entry: entry.run.root_seed):
            for tenant, after in _per_tenant(metric, item.metrics.run).items():
                before = control.get((item.run.root_seed, tenant))
                if before is not None and after is not None:
                    diffs.setdefault((name, tenant), []).append(before - after)
    family: dict[str, list[Fraction]] = {}
    members: dict[str, tuple[str, str | None]] = {}
    for (name, tenant), values in diffs.items():
        if len(values) < 2:
            continue
        where = "" if tenant is None else f"{_key(tenant)}."
        comparison_id = f"headline.{_key(metric)}.{where}{_key(baseline)}-{_key(name)}"
        family[comparison_id] = values
        members[comparison_id] = (name, tenant)
    results = compare_family(
        family,
        analysis_seed=analysis_seed,
        flips=flips,
        resamples=resamples,
        adjusted_resamples=adjusted_resamples,
    )
    return {members[key]: result for key, result in results.items()}


def paired_family(
    by_label: Mapping[str, Sequence[RunHeadline]],
    metric: str,
    *,
    baseline: str,
    analysis_seed: int = 0,
    flips: int = FLIPS,
    resamples: int = RESAMPLES_95,
    adjusted_resamples: int = RESAMPLES_ADJUSTED,
) -> dict[str, PairedComparison]:
    """Every label's paired comparison of a per-run ``metric`` with ``baseline``, as one Holm
    family.

    For each seed where both have a value, ``d_s`` is the baseline's value minus the
    label's; a label with fewer than two such seeds is left out. The comparison ID
    ``headline.<metric>.<baseline>-<label>`` keys the sign flips and the resamples.
    """
    if metric not in PAIRED_METRICS:
        raise ValueError(f"{metric!r} is not a per-run paired metric")
    found = _compare(
        by_label,
        metric,
        baseline=baseline,
        analysis_seed=analysis_seed,
        flips=flips,
        resamples=resamples,
        adjusted_resamples=adjusted_resamples,
    )
    return {name: result for (name, _), result in found.items()}


def paired_tenant_family(
    by_label: Mapping[str, Sequence[RunHeadline]],
    metric: str,
    *,
    baseline: str,
    analysis_seed: int = 0,
    flips: int = FLIPS,
    resamples: int = RESAMPLES_95,
    adjusted_resamples: int = RESAMPLES_ADJUSTED,
) -> dict[str, dict[str, PairedComparison]]:
    """Every label's paired comparison of a per-tenant ``metric`` with ``baseline``, tenant
    by tenant, as one Holm family over all labels and tenants.

    Seeds and labels are dropped as in ``paired_family``, per tenant. The comparison ID is
    ``headline.<metric>.<tenant>.<baseline>-<label>``.
    """
    if metric not in TENANT_METRICS:
        raise ValueError(f"{metric!r} is not a per-tenant paired metric")
    found = _compare(
        by_label,
        metric,
        baseline=baseline,
        analysis_seed=analysis_seed,
        flips=flips,
        resamples=resamples,
        adjusted_resamples=adjusted_resamples,
    )
    nested: dict[str, dict[str, PairedComparison]] = {}
    for (name, tenant), result in found.items():
        assert tenant is not None
        nested.setdefault(name, {})[tenant] = result
    return nested


def _mean(values: Sequence[Fraction | None]) -> tuple[Fraction | None, int]:
    """The mean of the defined values (``None`` without one) and how many are defined."""
    defined = [value for value in values if value is not None]
    return (sum(defined, Fraction(0)) / len(defined) if defined else None), len(defined)


def summarize(
    headlines: Sequence[RunHeadline],
    *,
    baseline: str = "throughput-greedy",
    analysis_seed: int = 0,
    flips: int = FLIPS,
    resamples: int = RESAMPLES_95,
    adjusted_resamples: int = RESAMPLES_ADJUSTED,
) -> dict[str, Any]:
    """Per-label seed means and each label's paired comparisons against ``baseline``.

    The M1 comparisons form the primary family (``paired_M1``): each gets the sign-flip
    permutation test with Holm's adjustment over the family, t, BCa and bootstrap-t
    intervals (also at the adjusted level), and the Wilcoxon signed-rank test with the
    Hodges-Lehmann estimate; a label tied with the baseline in every seed is reported as
    identical and not tested. M2 to M6, Jain, the tenant fair-share slowdown ``rho_u`` and
    the worst per-job fair-share slowdown get the same analysis with one Holm family per
    metric (``paired_secondary``), reported for reading only; ``rho_u`` is compared tenant
    by tenant, all its comparisons in one family. The headlines must share one gate, one
    slowdown floor and one experiment (``check_one_experiment``).
    """
    gates = sorted({headline.metrics.gate for headline in headlines})
    if len(gates) > 1:
        raise ValueError(f"Headlines mix the gates {', '.join(gates)}; summarize one gate")
    gate = gates[0] if gates else "shaken"
    taus = sorted({headline.tau_ms for headline in headlines})
    if len(taus) > 1:
        shown = ", ".join(f"{tau} ms" for tau in taus)
        raise ValueError(f"Headlines mix the slowdown floors {shown}; summarize one floor")
    tau = taus[0] if taus else TAU_MS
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
        mean_p95, p95_defined = _mean([run.p95_slowdown for run in runs])
        mean_share, share_defined = _mean([item.short.share for item in items])
        mean_rho, rho_defined = _mean([run.worst_fair_share_slowdown for run in runs])
        labels[name] = {
            "runs": len(items),
            "invalid": sum(not item.validity.valid for item in items),
            "mean_M1": sum((run.worst_slowdown for run in runs), Fraction(0)) / len(runs),
            "mean_M2": sum((run.mean_slowdown for run in runs), Fraction(0)) / len(runs),
            "mean_M3": sum((run.gini for run in runs), Fraction(0)) / len(runs),
            "mean_M4": mean_p95,
            "M4_defined": p95_defined,
            "mean_M5_useful_gpu_h": Fraction(sum(run.useful_gpu_ms for run in runs))
            / (GPU_HOUR_MS * len(runs)),
            "mean_M6_wasted_gpu_h": sum((run.wasted_gpu_hours for run in runs), Fraction(0))
            / len(runs),
            "mean_worst_exposed_jobs": Fraction(
                sum(item.short.exposed_jobs for item in items), len(items)
            ),
            "mean_M1_short_jobs": Fraction(
                sum(item.short.short_jobs for item in items), len(items)
            ),
            "mean_M1_short_share": mean_share,
            "M1_short_share_defined": share_defined,
            "mean_jain": sum(jains, Fraction(0)) / len(jains) if jains else None,
            "jain_defined": len(jains),
            "mean_worst_rho": mean_rho,
            "worst_rho_defined": rho_defined,
            "pairs": sum(_summary_counts(item)[0] for item in items),
            "testable": sum(_summary_counts(item)[1] for item in items),
            "gated_in": sum(_summary_counts(item)[2] for item in items),
            "harmed": sum(_summary_counts(item)[3] for item in items),
            "dose_gated_in": sum(_summary_counts(item)[4] for item in items),
            "mean_x": {
                tenant: sum((run.tenant_slowdown[tenant] for run in runs), Fraction(0)) / len(runs)
                for tenant in tenants
            },
            "mean_rho_u": {
                tenant: _mean([run.tenant_fair_share_slowdown[tenant] for run in runs])[0]
                for tenant in tenants
            },
        }
    options = {
        "analysis_seed": analysis_seed,
        "flips": flips,
        "resamples": resamples,
        "adjusted_resamples": adjusted_resamples,
    }
    return {
        "gate": gate,
        "tau_ms": tau,
        "baseline": baseline,
        "labels": labels,
        "paired_M1": paired_family(by_label, PRIMARY_METRIC, baseline=baseline, **options),
        "paired_secondary": {
            metric: (
                paired_tenant_family(by_label, metric, baseline=baseline, **options)
                if metric in TENANT_METRICS
                else paired_family(by_label, metric, baseline=baseline, **options)
            )
            for metric in SECONDARY_METRICS
        },
    }


GATE_TEXT = {
    "shaken": "indirect harm when its shaken-pair sign test gates it in",
    "floor": "indirect harm when it clears its 1 s placebo floor",
    "dose": "indirect harm when it clears its dose-matched placebo floor",
    "none": "all indirect harm, untested (A* = A + R)",
}
PAIRED_HEADER = (
    "| Policy | Seeds | Mean difference | + / - / 0 | Permutation p | Holm p "
    "| t 95% | BCa 95% | Bootstrap-t 95% | BCa adjusted | Wilcoxon p | Hodges-Lehmann |",
    "|---|---|---|---|---|---|---|---|---|---|---|---|",
)


def markdown(summary: dict[str, Any]) -> str:
    gate, tau, baseline = summary["gate"], summary["tau_ms"], summary["baseline"]
    lines = [
        f"# {'Ungated' if gate == 'none' else 'Gated'} headline metrics "
        f"(gate: {gate}, tau: {tau} ms)",
        "",
        f"Headline per job and event: direct time plus residual plus {GATE_TEXT[gate]}. "
        f"Every slowdown divides by max(R_j, tau) with tau = {tau} ms. Means over seeds.",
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
    lines += [
        "",
        f"Short-job share of M1: the share of the worst tenant's x_u contributed by its exposed "
        f"jobs with R_j < {tau} ms, undefined when x_u = 0. Means over seeds; the share's "
        "mean is over the runs where it is defined.",
        "",
        "| Policy | Mean short-job share (defined) | Mean short jobs | Mean exposed jobs |",
        "|---|---|---|---|",
    ]
    for name, row in summary["labels"].items():
        lines.append(
            f"| {name} | {_decimal(row['mean_M1_short_share'])} "
            f"({row['M1_short_share_defined']}) | {_decimal(row['mean_M1_short_jobs'], 2)} "
            f"| {_decimal(row['mean_worst_exposed_jobs'], 2)} |"
        )
    lines += [
        "",
        "| Policy | Mean M3 Gini | Mean M4 p95 (defined) | Mean M5 useful GPU-h "
        "| Mean M6 wasted GPU-h | Mean worst rho_j (defined) |",
        "|---|---|---|---|---|---|",
    ]
    for name, row in summary["labels"].items():
        lines.append(
            f"| {name} | {_decimal(row['mean_M3'])} | {_decimal(row['mean_M4'])} "
            f"({row['M4_defined']}) | {_decimal(row['mean_M5_useful_gpu_h'], 2)} "
            f"| {_decimal(row['mean_M6_wasted_gpu_h'], 2)} "
            f"| {_decimal(row['mean_worst_rho'])} ({row['worst_rho_defined']}) |"
        )
    lines += [
        "",
        "Mean tenant fair-share slowdown rho_u over the seeds where it is defined:",
        "",
        "| Policy | " + " | ".join(tenants) + " |",
        "|---|" + "---|" * len(tenants),
    ]
    for name, row in summary["labels"].items():
        cells = " | ".join(_decimal(row["mean_rho_u"].get(tenant)) for tenant in tenants)
        lines.append(f"| {name} | {cells} |")
    if summary["paired_M1"]:
        lines += [
            "",
            f"Paired M1, the primary family: {baseline} minus each policy, one family with "
            "Holm's adjustment:",
            "",
            *_paired_table(summary["paired_M1"]),
        ]
    secondary = {metric: rows for metric, rows in summary["paired_secondary"].items() if rows}
    if secondary:
        lines += [
            "",
            "Secondary metrics, reported for reading only: M1 is the primary family and no "
            "confirmatory claim rests on M2 to M6, Jain, rho_u or worst_rho. Each metric's "
            "comparisons form a Holm family of their own; rho_u is compared tenant by tenant, "
            f"all in one family. Differences are {baseline} minus each policy, so a positive "
            "difference favours the policy on M2, M3, M4, M6, rho_u and worst_rho and the "
            "baseline on M5 and Jain.",
        ]
        for metric, rows in secondary.items():
            if metric in TENANT_METRICS:
                lines += [
                    "",
                    f"Paired {metric} ({TENANT_METRICS[metric][0]}), tenant by tenant, one Holm "
                    "family over every policy and tenant:",
                    "",
                    *_tenant_table(rows),
                ]
                continue
            lines += [
                "",
                f"Paired {metric} ({PAIRED_METRICS[metric][0]}), Holm within {metric}:",
                "",
                *_paired_table(rows),
            ]
    return "\n".join(lines) + "\n"


def _paired_table(rows: Mapping[str, PairedComparison]) -> list[str]:
    return [*PAIRED_HEADER, *(_comparison_row(name, row) for name, row in rows.items())]


def _tenant_table(rows: Mapping[str, Mapping[str, PairedComparison]]) -> list[str]:
    header, rule = PAIRED_HEADER
    return [
        header.replace("| Policy |", "| Policy | Tenant |", 1),
        rule + "---|",
        *(
            _comparison_row(f"{name} | {tenant}", row)
            for name, by_tenant in rows.items()
            for tenant, row in by_tenant.items()
        ),
    ]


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


INTERVAL_METHODS = ("t", "bca", "bootstrap_t")
"""The order of ``PairedComparison.intervals`` and ``adjusted``."""
PAIRED_COLUMNS = (
    "metric",
    "family",
    "gate",
    "tau_ms",
    "baseline",
    "label",
    "tenant",
    "comparison_id",
    "seeds",
    "mean_difference",
    "positive",
    "negative",
    "zeros",
    "identical",
    "permutation_p",
    "permutation_exact",
    "holm_p",
    *(f"{method}_{end}" for method in INTERVAL_METHODS for end in ("lower", "upper")),
    "adjusted_alpha",
    *(f"adjusted_{method}_{end}" for method in INTERVAL_METHODS for end in ("lower", "upper")),
    "wilcoxon_p",
    "wilcoxon_method",
    "hodges_lehmann",
)


def _interval_cells(prefix: str, intervals: Sequence[Interval]) -> dict[str, object]:
    cells: dict[str, object] = {}
    for index, method in enumerate(INTERVAL_METHODS):
        interval = intervals[index] if index < len(intervals) else None
        cells[f"{prefix}{method}_lower"] = None if interval is None else interval.lower
        cells[f"{prefix}{method}_upper"] = None if interval is None else interval.upper
    return cells


def _members(
    metric: str, comparisons: Mapping[str, Any]
) -> list[tuple[str, str | None, PairedComparison]]:
    if metric in TENANT_METRICS:
        return [
            (name, tenant, row)
            for name, by_tenant in comparisons.items()
            for tenant, row in by_tenant.items()
        ]
    return [(name, None, row) for name, row in comparisons.items()]


def paired_rows(summary: Mapping[str, Any]) -> list[dict[str, str]]:
    """One row per comparison: M1 (family ``primary``), then M2 to M6, Jain, ``rho_u`` (one
    row per label and tenant) and ``worst_rho`` (family ``secondary``).

    Differences are the baseline minus the label; exact values are fractions, p-values of
    the permutation test and Holm fractions, bounds and the Wilcoxon p binary floats, and
    a value that does not apply (an identical comparison's tests, the tenant of a per-run
    metric) is empty.
    """
    families = {PRIMARY_METRIC: summary["paired_M1"], **summary["paired_secondary"]}
    rows: list[dict[str, str]] = []
    for metric, comparisons in families.items():
        for name, tenant, row in _members(metric, comparisons):
            permutation, wilcoxon = row.permutation, row.wilcoxon
            values: dict[str, object] = {
                "metric": metric,
                "family": "primary" if metric == PRIMARY_METRIC else "secondary",
                "gate": summary["gate"],
                "tau_ms": summary["tau_ms"],
                "baseline": summary["baseline"],
                "label": name,
                "tenant": tenant,
                "comparison_id": row.comparison_id,
                "seeds": row.n,
                "mean_difference": row.estimate,
                "positive": row.positive,
                "negative": row.negative,
                "zeros": row.zeros,
                "identical": row.identical,
                "permutation_p": None if permutation is None else permutation.p_value,
                "permutation_exact": None if permutation is None else permutation.exact,
                "holm_p": row.holm_p,
                **_interval_cells("", row.intervals),
                "adjusted_alpha": row.adjusted[0].alpha if row.adjusted else None,
                **_interval_cells("adjusted_", row.adjusted),
                "wilcoxon_p": None if wilcoxon is None else wilcoxon.p_value,
                "wilcoxon_method": None if wilcoxon is None else wilcoxon.method,
                "hodges_lehmann": None if wilcoxon is None else wilcoxon.hodges_lehmann,
            }
            rows.append({column: _text(values[column]) for column in PAIRED_COLUMNS})
    return rows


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
    """Write runs.csv, tenants.csv, tests.csv, paired.csv, summary.json and summary.md to a
    new folder; each records the gate and the slowdown floor."""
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
    return write_summary(headlines, out, baseline=baseline)


def write_summary(
    headlines: Sequence["RunHeadline | TableHeadline"], out: Path, *, baseline: str
) -> dict[str, Any]:
    """Write paired.csv, summary.json and summary.md to ``out``; none may exist yet."""
    for name in ("paired.csv", "summary.json", "summary.md"):
        if (out / name).exists():
            raise ValueError(f"{out / name} already exists")
    # TableHeadline carries every field summarize reads from a RunHeadline (the summaries
    # written from tables are byte-identical to the analyzer's), so both kinds are summarized.
    summary = summarize(headlines, baseline=baseline)  # pyright: ignore[reportArgumentType]
    _write_csv(out / "paired.csv", PAIRED_COLUMNS, paired_rows(summary))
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


def _optional(text: str) -> Fraction | None:
    return None if text == "" else Fraction(text)


def read_tables(
    folder: Path, runs: Sequence[Path], references: Sequence[Path]
) -> tuple[TableHeadline, ...]:
    """The headlines of an analysis folder read back from its runs.csv and tenants.csv, in
    the order the analysis wrote them, for ``write_summary``.

    ``runs`` and ``references`` are run folders or folders of run folders holding the
    manifests of the analysed runs and of their zero-event references; only manifest.json
    is read. Each row must match its run's manifest (folder, label and seed), and the
    tenant rows must share the run's gate and floor. The values are the exact ones the
    tables record, so the summary is the one the analysis writes from its headlines.
    """
    csv.field_size_limit(max(csv.field_size_limit(), 2**31 - 1))
    manifests = {_run_id(item): item for path in runs for item in load_manifests(path)}
    pool = {_run_id(item): item for path in references for item in load_manifests(path)}
    by_run: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (folder / "tenants.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            by_run[row["run_id"]].append(row)
    found: list[TableHeadline] = []
    with (folder / "runs.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            run_id = row["run_id"]
            if run_id not in manifests:
                raise ValueError(f"{folder}: no manifest for run {run_id}")
            if row["reference_run_id"] not in pool:
                raise ValueError(f"{folder}: no manifest for reference {row['reference_run_id']}")
            run, reference = manifests[run_id], pool[row["reference_run_id"]]
            if (run.path.name, label(run), str(run.root_seed)) != (
                row["folder"],
                row["label"],
                row["root_seed"],
            ):
                raise ValueError(f"{folder}: run {run_id} does not match its manifest")
            if row["valid"] not in ("true", "false"):
                raise ValueError(f"{folder}: run {run_id} has validity {row['valid']!r}")
            tenants = by_run.pop(run_id, [])
            if not tenants or any(
                (item["gate"], item["tau_ms"]) != (row["gate"], row["tau_ms"]) for item in tenants
            ):
                raise ValueError(f"{folder}: run {run_id} has no tenant rows of its gate and floor")
            useful = Fraction(row["M5_useful_gpu_h"]) * GPU_HOUR_MS
            if useful.denominator != 1:
                raise ValueError(f"{folder}: run {run_id} has useful work in partial ms")
            metrics = TableRun(
                worst_slowdown=Fraction(row["M1"]),
                mean_slowdown=Fraction(row["M2"]),
                gini=Fraction(row["M3_gini"]),
                p95_slowdown=_optional(row["M4_p95"]),
                useful_gpu_ms=int(useful),
                wasted_gpu_hours=Fraction(row["M6_wasted_gpu_h"]),
                jain=_optional(row["jain"]),
                worst_fair_share_slowdown=_optional(row["worst_fair_share_slowdown"]),
                tenant_slowdown={
                    item["tenant"]: Fraction(item["attributed_slowdown"]) for item in tenants
                },
                tenant_fair_share_slowdown={
                    item["tenant"]: _optional(item["fair_share_slowdown"]) for item in tenants
                },
            )
            short = ShortJobShare(
                row["worst_tenant"],
                int(row["worst_exposed_jobs"]),
                int(row["M1_short_jobs"]),
                _optional(row["M1_short_share"]),
            )
            pairs, testable, gated_in, harmed, kept = (
                int(row[name])
                for name in ("pairs", "testable", "gated_in", "harmed_pairs", "dose_gated_in")
            )
            found.append(
                TableHeadline(
                    run,
                    reference,
                    TableMetrics(row["gate"], metrics),
                    TableValidity(row["valid"] == "true"),
                    int(row["tau_ms"]),
                    short,
                    (pairs, testable, gated_in, harmed, kept),
                )
            )
    if by_run:
        raise ValueError(f"{folder}: tenant rows for runs missing from runs.csv")
    if not found:
        raise ValueError(f"{folder}: runs.csv has no runs")
    return tuple(found)
