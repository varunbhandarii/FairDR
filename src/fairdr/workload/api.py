"""Trace adaptation interface."""

from pathlib import Path
from typing import Protocol

from fairdr.model.inputs import JobSpec

FIRST_NEW_ARRIVAL_MS = 1_000
"""The earliest submit time of a job that arrives inside the window. Carry-over jobs enter
at 0 ms (running at the window start) or 1 ms (queued at the window start)."""


class WorkloadAdapter(Protocol):
    def load(self, path: Path, *, root_seed: int) -> tuple[JobSpec, ...]: ...
