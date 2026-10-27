"""Read stored run exports back into the engine's record types, without repairing them.

A run directory holds ``manifest.json`` and the raw CSV files of the run-output record
(D18): one column per dataclass field, integers in decimal, optional values blank, enums
by their closed values, and nested records as compact JSON. Any deviation raises.
"""

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from fairdr.model.records import (
    CapViolation,
    DirectCharge,
    JobObservation,
    JobState,
    SimRecords,
    TransitionKind,
    TransitionReason,
    TransitionRecord,
)

type Parser = Callable[[str], Any]


def _int(text: str) -> int:
    if text != text.strip() or not text.lstrip("-").isdigit():
        raise ValueError(f"Expected an integer, got {text!r}")
    return int(text)


def _optional(parse: Parser) -> Parser:
    return lambda text: None if text == "" else parse(text)


def _allocation(text: str) -> tuple[tuple[int, int], ...]:
    value = json.loads(text)
    if not isinstance(value, list) or not all(
        isinstance(pair, list) and len(pair) == 2 and all(type(i) is int for i in pair)
        for pair in value
    ):
        raise ValueError(f"Invalid allocation {text!r}")
    return tuple((pair[0], pair[1]) for pair in value)


def _charge_from_json(value: Any) -> DirectCharge:
    names = [field.name for field in fields(DirectCharge)]
    if not isinstance(value, dict) or sorted(value) != sorted(names):
        raise ValueError("Invalid pending charge")
    for name in names:
        expected = str if name in ("tenant", "kind") else int
        if type(value[name]) is not expected:
            raise ValueError(f"Invalid pending charge field {name}")
    return DirectCharge(**value)


def _pending(text: str) -> tuple[DirectCharge, ...]:
    value = json.loads(text)
    if not isinstance(value, list):
        raise ValueError("Pending charges must be a JSON list")
    return tuple(_charge_from_json(item) for item in value)


_OPTIONAL_INT = _optional(_int)
_TRANSITION: dict[str, Parser] = {
    "record_id": _int,
    "time_ms": _int,
    "kind": TransitionKind,
    "event_seq": _int,
    "job_id": _OPTIONAL_INT,
    "tenant": _optional(str),
    "node_id": _OPTIONAL_INT,
    "cause_event_id": _OPTIONAL_INT,
    "state_before": _optional(JobState),
    "state_after": _optional(JobState),
    "reason": TransitionReason,
    "allocation_before": _allocation,
    "allocation_after": _allocation,
    "power_before_w": _int,
    "power_after_w": _int,
    "cap_w": _OPTIONAL_INT,
    "progress_before_ms": _OPTIONAL_INT,
    "progress_after_ms": _OPTIONAL_INT,
    "saved_progress_ms": _OPTIONAL_INT,
}
_CHARGE: dict[str, Parser] = {
    field.name: (str if field.name in ("tenant", "kind") else _int)
    for field in fields(DirectCharge)
}
_VIOLATION: dict[str, Parser] = {field.name: _int for field in fields(CapViolation)}
_OBSERVATION: dict[str, Parser] = {
    "job_id": _int,
    "tenant": str,
    "gpus": _int,
    "state": JobState,
    "progress_ms": _int,
    "executed_ms": _int,
    "rollback_ms": _int,
    "first_start_ms": _OPTIONAL_INT,
    "finish_ms": _OPTIONAL_INT,
    "pending_charges": _pending,
}


def _read[T](
    path: Path, record_type: Callable[..., T], parsers: dict[str, Parser]
) -> tuple[T, ...]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header != list(parsers):
            raise ValueError(f"{path.name}: unexpected columns {header}")
        rows = []
        for line, row in enumerate(reader, start=2):
            if len(row) != len(parsers):
                raise ValueError(f"{path.name}:{line}: expected {len(parsers)} cells")
            try:
                values = zip(parsers.items(), row, strict=True)
                rows.append(record_type(**{name: parse(cell) for (name, parse), cell in values}))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path.name}:{line}: {error}") from error
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class StoredRun:
    """One exported run: its manifest, emitted records and final job observations."""

    path: Path
    manifest: dict[str, Any]
    records: SimRecords
    observations: tuple[JobObservation, ...]

    @property
    def configuration(self) -> dict[str, Any]:
        return self.manifest["configuration"]

    @property
    def root_seed(self) -> int:
        return self.configuration["root_seed"]

    @property
    def policy(self) -> str:
        return self.configuration["policy"]["name"]

    @property
    def inputs_sha256(self) -> str:
        return self.manifest["identity"]["inputs_sha256"]


def load_run(path: Path) -> StoredRun:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or "configuration" not in manifest:
        raise ValueError(f"{path}: manifest has no configuration")
    records = SimRecords(
        _read(path / "transitions.csv", TransitionRecord, _TRANSITION),
        _read(path / "charges.csv", DirectCharge, _CHARGE),
        _read(path / "violations.csv", CapViolation, _VIOLATION),
    )
    if manifest.get("cap_violation_count") != len(records.violations):
        raise ValueError(f"{path}: manifest violation count disagrees with violations.csv")
    observations = _read(path / "observations.csv", JobObservation, _OBSERVATION)
    return StoredRun(path, manifest, records, observations)


def load_runs(root: Path) -> tuple[StoredRun, ...]:
    """Every run directory directly under ``root``, in name order; staging folders skipped."""
    return tuple(
        load_run(path)
        for path in sorted(root.iterdir())
        if path.is_dir() and not path.name.startswith(".")
    )
