"""Parallel, resumable execution of a sweep, with a results index.

The parent process reads the clean checkout once, expands the sweep, binds each run to
its calendar and fixes every run identity before anything executes. Workers start with
the ``spawn`` method on every platform, load each workload slice once, check that it
still hashes to the planned identity, run, and export atomically. A run's output depends
only on its configuration and inputs: seeds come from the configuration, never from the
worker, and the index is written in run-identity order. A run whose manifest already
exists is skipped, so an interrupted sweep resumes by running it again.
"""

import csv
import hashlib
import json
import multiprocessing
import os
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns

from fairdr.config import AttributionConfig, RunConfig, SweepConfig
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.identity import make_run_identity
from fairdr.experiments.output import write_result
from fairdr.experiments.single import (
    Provenance,
    RunResult,
    checkout,
    effective_config,
    history_bytes,
    prepare,
    simulate,
)
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import history_path

INDEX_COLUMNS = (
    "run_id",
    "folder",
    "status",
    "error",
    "root_seed",
    "policy",
    "event_count",
    "sweep_sha256",
    "config_sha256",
    "inputs_sha256",
    "git_commit",
    "final_digest",
    "cap_violation_count",
    "attribution",
    "window_ms",
    "placebo_k",
    "shake_k",
    "dose_k",
    "wall_time_ns",
)


@dataclass(frozen=True, slots=True)
class Attribution:
    """Forked attribution branch counts; the window comes from each run's configuration."""

    placebos: int
    shakes: int = 0
    shake_kind: str = "hold"
    dose_placebos: int = 0


@dataclass(frozen=True, slots=True)
class PlannedRun:
    """One expanded run with its calendar and the identity its export must carry."""

    config: RunConfig
    events: tuple[CurtailmentEvent, ...]
    run_id: str
    reference_draws: tuple[tuple[int, int], ...] = ()
    """(event ID, reference draw) for the calendar's events, read by the horizon planner's
    forecast only; not part of the identity."""


class SweepFailedError(RuntimeError):
    """Some runs failed; the index at ``index`` records each failure."""

    def __init__(self, index: Path, failures: Mapping[str, str]) -> None:
        super().__init__(f"{len(failures)} run(s) failed; see {index}")
        self.index = index
        self.failures = dict(failures)


def with_window(sweep: SweepConfig, window_ms: int | None) -> SweepConfig:
    """The sweep with its base attribution window set to ``window_ms``.

    ``None`` runs each window to the next notice or the horizon. A sweep whose grid varies
    the window, or whose base already sets another one, is refused rather than overridden.
    """
    if any(axis.path == "attribution.window_ms" for axis in sweep.grid):
        raise ValueError("The sweep grid already varies the attribution window")
    current = sweep.base.attribution.window_ms
    if current is not None and current != window_ms:
        raise ValueError(f"The sweep base already sets the attribution window to {current} ms")
    document = sweep.model_dump()
    document["base"]["attribution"] = AttributionConfig(window_ms=window_ms).model_dump()
    return SweepConfig.model_validate(document)


def load_calendar(path: Path) -> dict[int, tuple[CurtailmentEvent, ...]]:
    """Read a calibrated calendar CSV into each seed's events, in notice order."""
    calendar: dict[int, list[CurtailmentEvent]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"seed", "event_id", "notice_ms", "start_ms", "end_ms", "target_w"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Calibrated event CSV is missing required columns")
        for row in reader:
            fields = ("event_id", "notice_ms", "start_ms", "end_ms", "target_w")
            event = CurtailmentEvent(*(int(row[field]) for field in fields))
            calendar.setdefault(int(row["seed"]), []).append(event)
    return {
        seed: tuple(sorted(events, key=lambda event: (event.notice_ms, event.event_id)))
        for seed, events in sorted(calendar.items())
    }


def load_reference_draws(path: Path) -> dict[int, dict[int, int]]:
    """Read each seed's reference draws (event ID to ``P_ref``) from a calibrated calendar
    CSV; empty when the calendar has no ``P_ref`` column."""
    draws: dict[int, dict[int, int]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or "P_ref" not in reader.fieldnames:
            return {}
        for row in reader:
            seed, event_id = int(row["seed"]), int(row["event_id"])
            if event_id in draws.setdefault(seed, {}):
                raise ValueError(f"Seed {seed} lists event {event_id} twice")
            draws[seed][event_id] = int(row["P_ref"])
    return draws


def plan(
    sweep: SweepConfig,
    *,
    git_commit: str,
    lockfile: bytes,
    workload_sha256: Callable[[str], str],
    calendar: Mapping[int, tuple[CurtailmentEvent, ...]] | None = None,
    reference: bool = False,
    history_sha256: Callable[[str], str] | None = None,
    reference_draws: Mapping[int, Mapping[int, int]] | None = None,
) -> tuple[PlannedRun, ...]:
    """Expand the sweep and fix each run's calendar and identity, in run-identity order.

    A reference run has an empty calendar. Otherwise the calendar is the seed's rows of
    ``calendar`` when given, else the sweep's configured events. ``reference_draws``
    (seed to event ID to ``P_ref``) travels with each run for the horizon planner's
    forecast, which needs a draw for every event of its calendar.
    """
    if reference and calendar is not None:
        raise ValueError("A reference sweep has no calendar")
    planned: dict[str, PlannedRun] = {}
    for config in sweep.expand():
        if reference:
            events: tuple[CurtailmentEvent, ...] = ()
        elif calendar is not None:
            if config.root_seed not in calendar:
                raise ValueError(f"The calendar has no events for seed {config.root_seed}")
            events = calendar[config.root_seed]
        else:
            events = tuple(CurtailmentEvent(**event.model_dump()) for event in config.events)
        effective = effective_config(config, events)
        history = None
        if effective.reads_scheduler_history:
            if history_sha256 is None:
                raise ValueError("EASY dispatch needs the scheduler history file's hash")
            history = history_sha256(effective.workload_path)
        identity = make_run_identity(
            effective,
            git_commit=git_commit,
            lockfile=lockfile,
            inputs_sha256=workload_sha256(effective.workload_path),
            history_sha256=history,
        )
        if identity.run_id in planned:
            raise ValueError("Two runs of the sweep have the same identity")
        draws = dict((reference_draws or {}).get(config.root_seed, {}))
        kept = tuple(
            (event.event_id, draws[event.event_id]) for event in events if event.event_id in draws
        )
        if effective.policy.name == "horizon-planner" and len(kept) != len(events):
            raise ValueError(
                "The horizon planner's forecast needs each event's reference draw (P_ref); "
                f"the calendar of seed {config.root_seed} lacks some"
            )
        planned[identity.run_id] = PlannedRun(effective, events, identity.run_id, kept)
    return tuple(planned[run_id] for run_id in sorted(planned))


@dataclass(frozen=True, slots=True)
class _Worker:
    git_commit: str
    lockfile: bytes
    data_root: Path


_WORKER: _Worker | None = None
_WORKLOADS: dict[str, bytes] = {}
_JOBS: dict[tuple[str, int, str], tuple[JobSpec, ...]] = {}


def _initialize(git_commit: str, lockfile: bytes, data_root: Path) -> None:
    global _WORKER
    _WORKER = _Worker(git_commit, lockfile, data_root)
    _WORKLOADS.clear()
    _JOBS.clear()


def _jobs(worker: _Worker, config: RunConfig) -> tuple[bytes, tuple[JobSpec, ...]]:
    path = config.workload_path
    if path not in _WORKLOADS:
        _WORKLOADS[path] = (worker.data_root / path).read_bytes()
    # The adapter reads quotas, checkpoint defaults, the workload scenario and (for arrival
    # shaking) the horizon from the configuration, so jobs are shared only between runs
    # that agree on all of them.
    quotas = {tenant.tenant: tenant.quota_gpus for tenant in config.topology.tenants}
    key = (
        path,
        config.root_seed,
        json.dumps(
            [
                quotas,
                config.checkpoint.model_dump(mode="json"),
                config.workload.model_dump(mode="json"),
                config.reads_scheduler_history,
                config.horizon_ms,
            ],
            sort_keys=True,
        ),
    )
    if key not in _JOBS:
        adapter = HeliosSliceAdapter.for_config(config)
        _JOBS[key] = adapter.load(worker.data_root / path, root_seed=config.root_seed)
    return _WORKLOADS[path], _JOBS[key]


def _execute(run: PlannedRun, output_root: Path, attribution: Attribution | None) -> str:
    """Run one planned run in this process and export it; return its folder name."""
    worker = _WORKER
    if worker is None:
        raise RuntimeError("The sweep worker was not initialized")
    workload, jobs = _jobs(worker, run.config)
    prepared = prepare(
        run.config,
        jobs,
        run.events,
        provenance=Provenance(
            worker.git_commit,
            worker.lockfile,
            workload,
            history_bytes(worker.data_root, run.config),
        ),
        reference_draws=dict(run.reference_draws),
    )
    if prepared.identity.run_id != run.run_id:
        raise ValueError("The run's inputs changed after the sweep was planned")
    if attribution is None:
        return write_result(simulate(prepared), output_root).name
    started = perf_counter_ns()
    forked = run_attribution(
        prepared.inputs,
        prepared.policy,
        window_ms=run.config.attribution.window_ms,
        placebos=attribution.placebos,
        shakes=attribution.shakes,
        shake_kind=attribution.shake_kind,
        dose_placebos=attribution.dose_placebos,
        root_seed=prepared.config.root_seed,
    )
    result = RunResult(
        prepared.config,
        prepared.inputs,
        prepared.identity,
        forked.records,
        forked.observations,
        forked.final_digest,
        perf_counter_ns() - started,
    )
    return write_result(result, output_root, attribution=forked).name


def _manifest(folder: Path) -> dict[str, object] | None:
    path = folder / "manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _check_done(
    manifest: dict[str, object], run: PlannedRun, attribution: Attribution | None
) -> None:
    identity = manifest.get("identity")
    if not isinstance(identity, dict) or identity.get("run_id") != run.run_id:
        raise ValueError(f"Stored run {run.run_id[:16]} has another identity")
    stored = manifest.get("attribution", {"status": "not_computed"})
    wanted: dict[str, object] = (
        {"status": "not_computed"}
        if attribution is None
        else {
            "status": "provided",
            "window_ms": run.config.attribution.window_ms,
            "placebo_k": attribution.placebos,
            "shake_k": attribution.shakes,
            "shake_kind": attribution.shake_kind,
            "dose_k": attribution.dose_placebos,
        }
    )
    if stored != wanted:
        raise ValueError(
            f"Stored run {run.run_id[:16]} has attribution {stored}, not {wanted}; "
            "use another output root"
        )


def _row(run: PlannedRun, root: Path, error: str | None) -> list[object]:
    folder = root / run.run_id[:16]
    manifest = None if error is not None else _manifest(folder)
    base: list[object] = [
        run.run_id,
        folder.name if manifest is not None else "",
        "done" if manifest is not None else "failed",
        error or "",
        run.config.root_seed,
        run.config.policy.name,
        len(run.events),
        run.config.sweep_sha256 or "",
    ]
    if manifest is None:
        return base + [""] * (len(INDEX_COLUMNS) - len(base))
    identity = manifest["identity"]
    attribution = manifest.get("attribution", {"status": "not_computed"})
    assert isinstance(identity, dict) and isinstance(attribution, dict)
    return base + [
        identity["config_sha256"],
        identity["inputs_sha256"],
        identity["git_commit"],
        manifest["final_digest"],
        manifest["cap_violation_count"],
        attribution["status"],
        attribution.get("window_ms", ""),
        attribution.get("placebo_k", ""),
        attribution.get("shake_k", ""),
        attribution.get("dose_k", ""),
        manifest["wall_time_ns"],
    ]


def write_index(runs: Sequence[PlannedRun], root: Path, failures: Mapping[str, str]) -> Path:
    """Write the index of these runs atomically, named by the digest of their identities."""
    name = hashlib.sha256("\n".join(sorted(run.run_id for run in runs)).encode()).hexdigest()
    path = root / f"index-{name[:16]}.csv"
    with NamedTemporaryFile(
        "w", encoding="utf-8", newline="", dir=root, prefix=".index-", delete=False
    ) as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(INDEX_COLUMNS)
        for run in sorted(runs, key=lambda value: value.run_id):
            writer.writerow(_row(run, root, failures.get(run.run_id)))
    os.replace(stream.name, path)
    return path


def run_sweep(
    sweep: SweepConfig,
    out: Path,
    *,
    workers: int,
    calendar: Mapping[int, tuple[CurtailmentEvent, ...]] | None = None,
    reference: bool = False,
    attribution: Attribution | None = None,
    data_root: Path | None = None,
    reference_draws: Mapping[int, Mapping[int, int]] | None = None,
) -> Path:
    """Run every planned run not already stored under ``out``; return the results index.

    ``data_root`` resolves workload paths and defaults to the checkout root. Raises
    ``SweepFailedError`` after writing the index if any run failed.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("Use at least one worker")
    root, git_commit, lockfile = checkout()
    data = (data_root or root).resolve()
    hashes: dict[str, str] = {}

    def workload_sha256(path: str) -> str:
        if path not in hashes:
            hashes[path] = hashlib.sha256((data / path).read_bytes()).hexdigest()
        return hashes[path]

    def history_sha256(path: str) -> str:
        found = history_path(data / path)
        if not found.is_file():
            raise ValueError(f"EASY dispatch needs the scheduler history file {found.name}")
        return hashlib.sha256(found.read_bytes()).hexdigest()

    runs = plan(
        sweep,
        git_commit=git_commit,
        lockfile=lockfile,
        workload_sha256=workload_sha256,
        history_sha256=history_sha256,
        calendar=calendar,
        reference=reference,
        reference_draws=reference_draws,
    )
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    pending: list[PlannedRun] = []
    for run in runs:
        manifest = _manifest(out / run.run_id[:16])
        if manifest is None:
            pending.append(run)
        else:
            _check_done(manifest, run, attribution)
    failures: dict[str, str] = {}
    if workers == 1:
        _initialize(git_commit, lockfile, data)
        for run in pending:
            try:
                _execute(run, out, attribution)
            except Exception as error:  # Recorded in the index, then re-raised.
                failures[run.run_id] = f"{type(error).__name__}: {error}"
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=context,
            initializer=_initialize,
            initargs=(git_commit, lockfile, data),
        ) as pool:
            futures: list[tuple[PlannedRun, Future[str]]] = [
                (run, pool.submit(_execute, run, out, attribution)) for run in pending
            ]
            for run, future in futures:
                try:
                    future.result()
                except Exception as error:  # Recorded in the index, then re-raised.
                    failures[run.run_id] = f"{type(error).__name__}: {error}"
    if checkout()[1:] != (git_commit, lockfile):
        raise ValueError("The checkout changed while the sweep ran; its results are not valid")
    index = write_index(runs, out, failures)
    if failures:
        raise SweepFailedError(index, failures)
    return index
