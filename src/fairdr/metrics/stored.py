"""Read stored run exports back into the engine's record types, without repairing them.

A run directory holds ``manifest.json`` and the raw CSV files of the run-output record
one column per dataclass field, integers in decimal, optional values blank, enums
by their closed values, and nested records as compact JSON. Any deviation raises.

A run exported with forked attribution (manifest ``attribution.status`` = ``provided``)
also holds ``attributions.csv``, ``placebos.csv`` and ``windows.csv``; they are loaded
into ``StoredRun.attribution`` and must all be present. ``waiting.csv`` (each branch's
waiting-GPU step functions) is loaded when present; earlier exports lack it. Exports with
shaken pairs also hold ``shakes.csv`` and two more window columns; earlier exports have
neither. ``dose_placebos.csv`` (dose-matched placebo statistics) is loaded when present.

``load_manifest`` reads a run's manifest and attribution settings alone, and
``load_observations`` its final job observations alone, so that a run can be selected and
checked, or serve as a zero-event reference, without reading its other files.
"""

import csv
import json
from collections.abc import Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from fairdr.metrics.api import (
    AttributionRecord,
    DosePlaceboRecord,
    PlaceboRecord,
    ShakeRecord,
    WaitingRecord,
)
from fairdr.metrics.attribution import Window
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


_ATTRIBUTION: dict[str, Parser] = {
    field.name: (str if field.name == "tenant" else _int) for field in fields(AttributionRecord)
}
_WAITING: dict[str, Parser] = {
    field.name: (str if field.name in ("branch", "tenant") else _int)
    for field in fields(WaitingRecord)
}
_SHAKE: dict[str, Parser] = {
    field.name: (str if field.name == "tenant" else _int) for field in fields(ShakeRecord)
}
_PLACEBO: dict[str, Parser] = {
    field.name: (str if field.name == "tenant" else _int) for field in fields(PlaceboRecord)
}
_DOSE: dict[str, Parser] = {
    field.name: (str if field.name == "tenant" else _int) for field in fields(DosePlaceboRecord)
}


def _flag(text: str) -> bool:
    if text not in ("true", "false"):
        raise ValueError(f"Expected true or false, got {text!r}")
    return text == "true"


def _digest(text: str) -> str:
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ValueError(f"Invalid digest {text!r}")
    return text


def _pairs(text: str) -> tuple[tuple[str, int], ...]:
    value = json.loads(text)
    if not isinstance(value, dict) or not all(
        isinstance(name, str) and type(count) is int and count >= 0 for name, count in value.items()
    ):
        raise ValueError(f"Invalid eligible pairs {text!r}")
    return tuple(sorted(value.items(), key=lambda item: item[0].encode("utf-8")))


def _digests(text: str) -> tuple[str, ...]:
    value = json.loads(text)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"Invalid placebo digests {text!r}")
    return tuple(_digest(item) for item in value)


def _digest_pairs(text: str) -> tuple[tuple[str, str], ...]:
    value = json.loads(text)
    if not isinstance(value, list) or not all(
        isinstance(item, list) and len(item) == 2 and all(isinstance(d, str) for d in item)
        for item in value
    ):
        raise ValueError(f"Invalid shake digests {text!r}")
    return tuple((_digest(item[0]), _digest(item[1])) for item in value)


@dataclass(frozen=True, slots=True)
class StoredWindow:
    """One exported attribution window with its checks and branch digests."""

    window: Window
    after_window_gpu_ms: int
    counterfactual_digest: str
    eligible_pairs: tuple[tuple[str, int], ...]
    placebo_digests: tuple[str, ...]
    shaken_pairs: tuple[tuple[str, int], ...] = ()
    shake_digests: tuple[tuple[str, str], ...] = ()


def _window(
    *,
    event_id: int,
    cut_ms: int,
    window_end_ms: int,
    clipped: bool,
    after_window_gpu_ms: int,
    counterfactual_digest: str,
    eligible_pairs: tuple[tuple[str, int], ...],
    placebo_digests: tuple[str, ...],
    shaken_pairs: tuple[tuple[str, int], ...] = (),
    shake_digests: tuple[tuple[str, str], ...] = (),
) -> StoredWindow:
    return StoredWindow(
        Window(event_id, cut_ms, window_end_ms, clipped),
        after_window_gpu_ms,
        counterfactual_digest,
        eligible_pairs,
        placebo_digests,
        shaken_pairs,
        shake_digests,
    )


_WINDOW: dict[str, Parser] = {
    "event_id": _int,
    "cut_ms": _int,
    "window_end_ms": _int,
    "clipped": _flag,
    "after_window_gpu_ms": _int,
    "counterfactual_digest": _digest,
    "eligible_pairs": _pairs,
    "placebo_digests": _digests,
}
_SHAKEN_WINDOW: dict[str, Parser] = {
    **_WINDOW,
    "shaken_pairs": _pairs,
    "shake_digests": _digest_pairs,
}


@dataclass(frozen=True, slots=True)
class StoredAttribution:
    """A run's exported forked attribution: settings, windows, rows and placebos."""

    window_ms: int | None
    placebo_k: int
    windows: tuple[StoredWindow, ...]
    attributions: tuple[AttributionRecord, ...]
    placebos: tuple[PlaceboRecord, ...]
    waiting: tuple[WaitingRecord, ...] = ()
    shake_k: int = 0
    shakes: tuple[ShakeRecord, ...] = ()
    shake_kind: str = "hold"
    dose_k: int = 0
    dose_placebos: tuple[DosePlaceboRecord, ...] = ()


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


class _Manifested:
    """What a run's manifest says about it, for a class with a ``manifest`` field."""

    __slots__ = ()
    manifest: dict[str, Any]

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

    @property
    def history_sha256(self) -> str | None:
        """The scheduler history file's hash when the run's dispatch read it, else None."""
        return self.manifest["identity"].get("history_sha256")


@dataclass(frozen=True, slots=True)
class StoredRun(_Manifested):
    """One exported run: its manifest, emitted records and final job observations."""

    path: Path
    manifest: dict[str, Any]
    records: SimRecords
    observations: tuple[JobObservation, ...]
    attribution: StoredAttribution | None = None


@dataclass(frozen=True, slots=True)
class AttributionSettings:
    """A run's forked attribution settings as its manifest records them, without the rows."""

    window_ms: int | None
    placebo_k: int
    shake_k: int = 0
    shake_kind: str = "hold"
    dose_k: int = 0


@dataclass(frozen=True, slots=True)
class RunManifest(_Manifested):
    """One exported run's manifest and attribution settings, without its records."""

    path: Path
    manifest: dict[str, Any]
    attribution: AttributionSettings | None = None

    @classmethod
    def of(cls, run: StoredRun) -> "RunManifest":
        """The manifest part of a loaded run."""
        stored = run.attribution
        if stored is None:
            return cls(run.path, run.manifest)
        settings = AttributionSettings(
            stored.window_ms, stored.placebo_k, stored.shake_k, stored.shake_kind, stored.dose_k
        )
        return cls(run.path, run.manifest, settings)


def _manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or "configuration" not in manifest:
        raise ValueError(f"{path}: manifest has no configuration")
    return manifest


def load_manifest(path: Path) -> RunManifest:
    """A run's manifest and attribution settings, checked as ``load_run`` checks them."""
    manifest = _manifest(path)
    return RunManifest(path, manifest, _settings(path, manifest))


def load_observations(path: Path) -> tuple[JobObservation, ...]:
    """A run's final job observations, as ``load_run`` reads them."""
    return _read(path / "observations.csv", JobObservation, _OBSERVATION)


def load_run(path: Path) -> StoredRun:
    manifest = _manifest(path)
    records = SimRecords(
        _read(path / "transitions.csv", TransitionRecord, _TRANSITION),
        _read(path / "charges.csv", DirectCharge, _CHARGE),
        _read(path / "violations.csv", CapViolation, _VIOLATION),
    )
    if manifest.get("cap_violation_count") != len(records.violations):
        raise ValueError(f"{path}: manifest violation count disagrees with violations.csv")
    observations = load_observations(path)
    return StoredRun(path, manifest, records, observations, _attribution(path, manifest))


def _settings(path: Path, manifest: dict[str, Any]) -> AttributionSettings | None:
    settings = manifest.get("attribution", {"status": "not_computed"})
    if not isinstance(settings, dict) or settings.get("status") not in ("provided", "not_computed"):
        raise ValueError(f"{path}: invalid attribution settings in the manifest")
    if settings["status"] == "not_computed":
        return None
    window_ms, placebo_k = settings.get("window_ms"), settings.get("placebo_k")
    if (window_ms is not None and type(window_ms) is not int) or type(placebo_k) is not int:
        raise ValueError(
            f"{path}: attribution settings need an integer or null window_ms and integer placebo_k"
        )
    shake_k = settings.get("shake_k", 0)
    if type(shake_k) is not int:
        raise ValueError(f"{path}: attribution settings need an integer shake_k")
    dose_k = settings.get("dose_k", 0)
    if type(dose_k) is not int:
        raise ValueError(f"{path}: attribution settings need an integer dose_k")
    shake_kind = str(settings.get("shake_kind", "hold"))
    return AttributionSettings(window_ms, placebo_k, shake_k, shake_kind, dose_k)


def _attribution(path: Path, manifest: dict[str, Any]) -> StoredAttribution | None:
    settings = _settings(path, manifest)
    if settings is None:
        return None
    shaken = settings.shake_k > 0 or (path / "shakes.csv").is_file()
    dosed = settings.dose_k > 0 or (path / "dose_placebos.csv").is_file()
    return StoredAttribution(
        settings.window_ms,
        settings.placebo_k,
        _read(path / "windows.csv", _window, _SHAKEN_WINDOW if shaken else _WINDOW),
        _read(path / "attributions.csv", AttributionRecord, _ATTRIBUTION),
        _read(path / "placebos.csv", PlaceboRecord, _PLACEBO),
        waiting=_read(path / "waiting.csv", WaitingRecord, _WAITING)
        if (path / "waiting.csv").is_file()
        else (),
        shake_k=settings.shake_k,
        shakes=_read(path / "shakes.csv", ShakeRecord, _SHAKE) if shaken else (),
        shake_kind=settings.shake_kind,
        dose_k=settings.dose_k,
        dose_placebos=_read(path / "dose_placebos.csv", DosePlaceboRecord, _DOSE) if dosed else (),
    )


def load_runs(root: Path) -> tuple[StoredRun, ...]:
    """Every run directory directly under ``root``, in name order; staging folders skipped."""
    return tuple(
        load_run(path)
        for path in sorted(root.iterdir())
        if path.is_dir() and not path.name.startswith(".")
    )
