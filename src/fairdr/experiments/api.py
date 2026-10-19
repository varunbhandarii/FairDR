"""Experiment execution boundary."""

from pathlib import Path
from typing import Protocol

from fairdr.config import RunConfig


class ExperimentRunner(Protocol):
    def run(self, config: RunConfig, output_dir: Path) -> Path: ...
