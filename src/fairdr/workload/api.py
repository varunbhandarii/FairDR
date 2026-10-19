"""Trace adaptation interface."""

from pathlib import Path
from typing import Protocol

from fairdr.model.inputs import JobSpec


class WorkloadAdapter(Protocol):
    def load(self, path: Path, *, root_seed: int) -> tuple[JobSpec, ...]: ...
