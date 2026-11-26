"""Single-run orchestration; offline results never enter an online policy view."""

import csv
import hashlib
import io
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from fairdr.config import RunConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.identity import RunIdentity, make_run_identity
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobObservation, SimRecords
from fairdr.policies.api import CurtailmentPolicy
from fairdr.workload.attributes import scenario_predicted_service_ms
from fairdr.workload.estimates import history_path
from fairdr.workload.shake import shaken_submit_ms


@dataclass(frozen=True, slots=True)
class RunResult:
    """Effective inputs, provenance and engine output at the half-open run horizon.

    ``config`` contains the supplied calendar. ``identity.inputs_sha256`` hashes the
    configured workload file's exact bytes. Wall time is operational metadata only.
    """

    config: RunConfig
    inputs: EngineInputs
    identity: RunIdentity
    records: SimRecords
    observations: tuple[JobObservation, ...]
    final_digest: bytes
    wall_time_ns: int


@dataclass(frozen=True, slots=True)
class Provenance:
    """The committed code, locked dependencies and exact workload bytes a run uses."""

    git_commit: str
    lockfile: bytes
    workload: bytes
    history: bytes | None = None


@dataclass(frozen=True, slots=True)
class PreparedRun:
    """A run's effective configuration, engine inputs, identity and configured policy."""

    config: RunConfig
    inputs: EngineInputs
    identity: RunIdentity
    policy: CurtailmentPolicy[Any]


def checkout() -> tuple[Path, str, bytes]:
    """The clean Git checkout this source belongs to: its root, commit and lockfile."""

    def git(*args: str) -> str:
        result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        if result.returncode:
            raise ValueError("Run from the FairDR Git checkout with Git installed")
        return result.stdout.strip()

    root = Path(git("rev-parse", "--show-toplevel"))
    if root.resolve() not in Path(__file__).resolve().parents:
        raise ValueError("The imported FairDR source must belong to the current Git checkout")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Commit source changes before running; the working tree is dirty")
    return root, git("rev-parse", "HEAD"), (root / "uv.lock").read_bytes()


def history_bytes(data_root: Path, config: RunConfig) -> bytes | None:
    """The scheduler history file's bytes when the run's dispatch reads it, else None."""
    if not config.reads_scheduler_history:
        return None
    path = history_path(data_root / config.workload_path)
    if not path.is_file():
        raise ValueError(
            f"EASY dispatch with {config.workload.scheduler_estimate} estimates needs the "
            f"scheduler history file {path.name} beside the slice"
        )
    return path.read_bytes()


def _provenance(config: RunConfig) -> tuple[str, bytes, bytes, bytes | None]:
    root, commit, lockfile = checkout()
    workload = (root / config.workload_path).read_bytes()
    return commit, lockfile, workload, history_bytes(root, config)


def _slice_rows(raw: bytes) -> dict[int, dict[str, str]]:
    """The hashed slice's rows by job ID, after checking its exact column set."""
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    required = {
        "job_id",
        "tenant",
        "user",
        "submit_ms",
        "service_ms",
        "gpus",
        "recorded_nodes",
        "carry_over",
        "state",
    }
    if (
        reader.fieldnames is None
        or set(reader.fieldnames) != required
        or len(reader.fieldnames) != len(required)
    ):
        raise ValueError("Workload must be the agreed seed-free slice CSV")
    rows: dict[int, dict[str, str]] = {}
    for row in reader:
        try:
            identifier = int(row["job_id"])
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid workload slice row") from error
        if identifier in rows:
            raise ValueError("Duplicate job ID in workload slice")
        rows[identifier] = row
    return rows


def _validate_slice(raw: bytes, jobs: Sequence[JobSpec], config: RunConfig) -> None:
    """Check that the supplied materialized jobs replay exactly the hashed source rows.

    With arrival shaking, each row's submit time is the one the configured root seed
    shakes it to; otherwise it is the recorded one.
    """
    rows: dict[int, tuple[str, str, int, int, int, int]] = {}
    shake = config.workload.arrival_shake
    for identifier, row in _slice_rows(raw).items():
        try:
            submit_ms = int(row["submit_ms"])
            if shake:
                submit_ms = shaken_submit_ms(
                    identifier, submit_ms, config.root_seed, config.horizon_ms
                )
            rows[identifier] = (
                row["tenant"],
                row["user"],
                submit_ms,
                int(row["service_ms"]),
                int(row["gpus"]),
                int(row["recorded_nodes"]),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid workload slice row") from error
    supplied = {
        job.job_id: (job.tenant, job.user, job.submit_ms, job.service_ms, job.gpus, job.nodes)
        for job in jobs
    }
    if len(supplied) != len(jobs) or rows != supplied:
        raise ValueError("Materialized jobs do not match the hashed workload slice")


def _validate_predictions(raw: bytes, jobs: Sequence[JobSpec], config: RunConfig) -> None:
    """Check that every prediction is the one the configured workload scenario materializes.

    Run after ``_validate_slice``, which binds the jobs to the slice's rows.
    """
    rows = _slice_rows(raw)
    for job in jobs:
        expected = scenario_predicted_service_ms(
            job.job_id, job.service_ms, config.root_seed, config.workload, rows[job.job_id]["state"]
        )
        if job.predicted_service_ms != expected:
            raise ValueError(
                f"Job {job.job_id}'s prediction does not match the configured workload scenario"
            )


def effective_config(config: RunConfig, events: Sequence[CurtailmentEvent]) -> RunConfig:
    """The configuration with the supplied calendar, in notice order, as the run records it."""
    raw = config.model_dump()
    ordered = sorted(events, key=lambda event: (event.notice_ms, event.event_id))
    raw["events"] = [asdict(event) for event in ordered]
    return RunConfig.model_validate(raw)


def prepare(
    config: RunConfig,
    jobs: Sequence[JobSpec],
    events: Sequence[CurtailmentEvent],
    *,
    provenance: Provenance | None = None,
    reference_draws: Mapping[int, int] | None = None,
) -> PreparedRun:
    """Bind materialized inputs to their provenance; read it from Git unless supplied.

    ``reference_draws`` (event ID to the calibrated calendar's ``P_ref``) reaches only the
    horizon planner's forecast. It is not part of the run identity: it is the zero-event
    reference's draw, a function of the same configuration and workload."""
    inputs = build_engine_inputs(config, jobs, events)
    effective = effective_config(config, inputs.events)
    if provenance is None:
        provenance = Provenance(*_provenance(effective))
    _validate_slice(provenance.workload, inputs.jobs, effective)
    _validate_predictions(provenance.workload, inputs.jobs, effective)
    history = provenance.history if effective.reads_scheduler_history else None
    if effective.reads_scheduler_history and history is None:
        raise ValueError("EASY dispatch needs the scheduler history file")
    identity = make_run_identity(
        effective,
        git_commit=provenance.git_commit,
        lockfile=provenance.lockfile,
        inputs_sha256=hashlib.sha256(provenance.workload).hexdigest(),
        history_sha256=None if history is None else hashlib.sha256(history).hexdigest(),
    )
    policy = build_policy(
        effective, inputs.tenants, effective.root_seed, inputs.events, reference_draws
    )
    return PreparedRun(effective, inputs, identity, policy)


def simulate(prepared: PreparedRun) -> RunResult:
    """Run a prepared run to its half-open horizon and return its offline output."""
    started = perf_counter_ns()
    sim = engine.create_sim(prepared.inputs, prepared.policy)
    engine.run_until(sim, prepared.inputs.horizon_ms)
    output = engine.records(sim)
    observations = engine.observe_jobs(sim)
    final_digest = engine.digest(sim)
    if len(final_digest) != 32:
        raise ValueError("The engine must return its canonical 32-byte digest")
    return RunResult(
        prepared.config,
        prepared.inputs,
        prepared.identity,
        output,
        observations,
        final_digest,
        perf_counter_ns() - started,
    )


def run(
    config: RunConfig,
    jobs: Sequence[JobSpec],
    events: Sequence[CurtailmentEvent],
    *,
    reference_draws: Mapping[int, int] | None = None,
) -> RunResult:
    """Run materialized inputs in a clean committed checkout and return offline output."""
    return simulate(prepare(config, jobs, events, reference_draws=reference_draws))
