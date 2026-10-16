"""Public engine contract. All operations await an event-loop implementation."""

from fairdr.model.records import Perturbation


class Sim:
    """Opaque mutable engine state, including policy state, heap, and counters."""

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
    """Policy returned an invalid or conflicting action."""


class InvalidForkError(ValueError):
    """The requested intervention cannot be applied at this snapshot."""


def run_until(sim: Sim, t_ms: int) -> Sim:
    """Advance to t_ms, leaving events exactly at t_ms pending."""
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
