"""Public engine contract. All operations await an event-loop implementation."""

from dataclasses import dataclass
from typing import Any

from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import JobObservation, NodeSpec, Perturbation, PowerModelSpec, SimRecords
from fairdr.policies.api import CurtailmentPolicy


@dataclass(frozen=True, slots=True)
class EngineInputs:
    """Everything a run consumes, materialized before time zero. The engine draws nothing."""

    jobs: tuple[JobSpec, ...]
    tenants: tuple[TenantSpec, ...]
    nodes: tuple[NodeSpec, ...]
    power: PowerModelSpec
    events: tuple[CurtailmentEvent, ...]
    resume_ramp_ms: int
    horizon_ms: int


class Sim:
    """Opaque mutable engine state, including policy state, heap, and counters.

    A Sim holds an immutable reference to its policy and the policy's configuration
    identity; both are part of the digest, so a fork always continues the same policy.
    """

    now_ms: int

    def __init__(self) -> None:
        raise NotImplementedError("The simulator engine is not implemented")


class Snapshot:
    """Isolated snapshot of all state that affects continuation."""

    now_ms: int

    def __init__(self) -> None:
        raise NotImplementedError("Simulator snapshots are not implemented")


class InvalidInputError(ValueError):
    """Input violates an engine invariant."""


class InvalidActionError(ValueError):
    """Policy returned a structurally invalid action, such as an unknown job."""


class InvalidForkError(ValueError):
    """The requested intervention cannot be applied at this snapshot."""


def create_sim(inputs: EngineInputs, policy: CurtailmentPolicy[Any]) -> Sim:
    """Validate inputs, schedule arrivals and calendar events at time zero, and bind policy."""
    raise NotImplementedError("The simulator engine is not implemented")


def run_until(sim: Sim, t_ms: int) -> Sim:
    """Advance to t_ms, leaving events exactly at t_ms pending."""
    raise NotImplementedError("The simulator engine is not implemented")


def records(sim: Sim, *, after_record_id: int | None = None) -> SimRecords:
    """Records with record_id greater than after_record_id, read at a run_until boundary."""
    raise NotImplementedError("The simulator engine is not implemented")


def observe_jobs(sim: Sim) -> tuple[JobObservation, ...]:
    """Offline per-job state, including the pending charge slice; for metrics only."""
    raise NotImplementedError("The simulator engine is not implemented")


def snapshot(sim: Sim) -> Snapshot:
    """Copy mutable state without changing the source simulation."""
    raise NotImplementedError("Simulator snapshots are not implemented")


def restore(snap: Snapshot) -> Sim:
    """Restore an independent simulation with no shared mutable storage."""
    raise NotImplementedError("Simulator restore is not implemented")


def fork(
    snap: Snapshot,
    *,
    drop_event: int | None = None,
    perturb: Perturbation | None = None,
) -> Sim:
    """Restore, remove an event before its notice, then optionally apply a hold."""
    raise NotImplementedError("Simulator forks are not implemented")


def digest(sim: Sim) -> bytes:
    """Return a 32-byte BLAKE2b digest of canonical complete engine state."""
    raise NotImplementedError("Simulator digest is not implemented")
