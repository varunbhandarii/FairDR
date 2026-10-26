"""Single-run orchestration; offline results never enter an online policy view."""

from collections.abc import Sequence
from dataclasses import dataclass

from fairdr.config import RunConfig
from fairdr.core.engine import EngineInputs
from fairdr.experiments.identity import RunIdentity
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobObservation, SimRecords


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


def run(
    config: RunConfig, jobs: Sequence[JobSpec], events: Sequence[CurtailmentEvent]
) -> RunResult:
    """Run materialized inputs in a clean committed checkout and return offline output."""
    raise NotImplementedError("Single-run execution is not implemented")
