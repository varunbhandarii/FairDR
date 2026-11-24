"""Single-run orchestration; offline results never enter an online policy view."""

import csv
import hashlib
import io
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns

from fairdr.config import RunConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.identity import RunIdentity, make_run_identity
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobObservation, SimRecords
from fairdr.workload.attributes import scenario_predicted_service_ms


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


def _provenance(config: RunConfig) -> tuple[str, bytes, bytes]:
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
    commit = git("rev-parse", "HEAD")
    return commit, (root / "uv.lock").read_bytes(), (root / config.workload_path).read_bytes()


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


def _validate_slice(raw: bytes, jobs: Sequence[JobSpec]) -> None:
    """Check that the supplied materialized jobs replay exactly the hashed source rows."""
    rows: dict[int, tuple[str, str, int, int, int, int]] = {}
    for identifier, row in _slice_rows(raw).items():
        try:
            rows[identifier] = (
                row["tenant"],
                row["user"],
                int(row["submit_ms"]),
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


def run(
    config: RunConfig, jobs: Sequence[JobSpec], events: Sequence[CurtailmentEvent]
) -> RunResult:
    """Run materialized inputs in a clean committed checkout and return offline output."""
    inputs = build_engine_inputs(config, jobs, events)
    raw = config.model_dump()
    raw["events"] = [asdict(event) for event in inputs.events]
    effective = RunConfig.model_validate(raw)
    commit, lockfile, workload = _provenance(effective)
    _validate_slice(workload, inputs.jobs)
    _validate_predictions(workload, inputs.jobs, effective)
    identity = make_run_identity(
        effective,
        git_commit=commit,
        lockfile=lockfile,
        inputs_sha256=hashlib.sha256(workload).hexdigest(),
    )
    policy = build_policy(effective, inputs.tenants, effective.root_seed)
    started = perf_counter_ns()
    sim = engine.create_sim(inputs, policy)
    engine.run_until(sim, inputs.horizon_ms)
    output = engine.records(sim)
    observations = engine.observe_jobs(sim)
    final_digest = engine.digest(sim)
    if len(final_digest) != 32:
        raise ValueError("The engine must return its canonical 32-byte digest")
    return RunResult(
        effective, inputs, identity, output, observations, final_digest, perf_counter_ns() - started
    )
