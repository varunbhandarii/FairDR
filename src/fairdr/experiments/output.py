"""Atomic, non-overwriting export of offline run records and optional exact metrics."""

import csv
import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, fields, is_dataclass
from enum import Enum
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fairdr.experiments.attribution import AttributionResult
from fairdr.experiments.single import RunResult
from fairdr.metrics.api import (
    AttributionRecord,
    DosePlaceboRecord,
    PlaceboRecord,
    ShakeRecord,
    TenantMetrics,
    WaitingRecord,
)
from fairdr.metrics.placebo import HOLD_MS
from fairdr.model.records import CapViolation, DirectCharge, JobObservation, TransitionRecord
from fairdr.rng import BIT_GENERATOR, ENCODING_VERSION
from fairdr.workload.attributes import prediction_accuracy


def _json(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Fraction):
        return f"{value.numerator}/{value.denominator}"
    if is_dataclass(value) and not isinstance(value, type):
        return _json(asdict(value))
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json(item) for item in value]
    return value


def _csv(path: Path, record_type: Any, records: Sequence[Any]) -> None:
    columns = [field.name for field in fields(record_type)]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for record in records:
            row = []
            for field in columns:
                value = _json(getattr(record, field))
                if value is None:
                    value = ""
                elif isinstance(value, (list, dict)):
                    value = json.dumps(value, sort_keys=True, separators=(",", ":"))
                row.append(value)
            writer.writerow(row)


def _predictions(result: RunResult) -> dict[str, Any]:
    """The run's prediction scenario and how far its materialized predictions are off."""
    summary: dict[str, Any] = {
        "scenario": result.config.workload.model_dump(
            mode="json", exclude={"scheduler_estimate", "arrival_shake"}
        ),
        "jobs": len(result.inputs.jobs),
        "relative_rmse": None,
        "within_100_percent": None,
    }
    if result.inputs.jobs:
        accuracy = prediction_accuracy(
            (job.service_ms, job.predicted_service_ms) for job in result.inputs.jobs
        )
        summary["relative_rmse"] = accuracy.relative_rmse
        summary["within_100_percent"] = _json(accuracy.within_100_percent)
    return summary


def _windows(path: Path, attribution: AttributionResult) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "event_id",
                "cut_ms",
                "window_end_ms",
                "clipped",
                "after_window_gpu_ms",
                "counterfactual_digest",
                "eligible_pairs",
                "placebo_digests",
                "shaken_pairs",
                "shake_digests",
            ]
        )
        for item in attribution.windows:
            writer.writerow(
                [
                    item.window.event_id,
                    item.window.cut_ms,
                    item.window.end_ms,
                    str(item.window.clipped).lower(),
                    item.after_window_gpu_ms,
                    item.counterfactual_digest.hex(),
                    json.dumps(dict(item.eligible_pairs), sort_keys=True, separators=(",", ":")),
                    json.dumps(
                        [value.hex() for value in item.placebo_digests], separators=(",", ":")
                    ),
                    json.dumps(dict(item.shaken_pairs), sort_keys=True, separators=(",", ":")),
                    json.dumps(
                        [[left.hex(), right.hex()] for left, right in item.shake_digests],
                        separators=(",", ":"),
                    ),
                ]
            )


def write_result(
    result: RunResult,
    output_root: Path,
    *,
    metrics: Sequence[TenantMetrics] | None = None,
    attribution: AttributionResult | None = None,
) -> Path:
    """Commit a complete export under the first 16 identity characters; never repair a run.

    With ``attribution``, which must come from the same run, the export adds per-event
    attribution rows, placebo, shaken-pair and dose-matched placebo statistics, and window
    rows with every branch digest.
    """
    if attribution is not None and (
        attribution.final_digest != result.final_digest
        or attribution.records != result.records
        or attribution.observations != result.observations
    ):
        raise ValueError("The attribution belongs to a different run")
    if attribution is not None and attribution.placebo_hold_ms != HOLD_MS:
        raise ValueError("Only placebos with the standard 1 s hold are exported")
    root = output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / result.identity.run_id[:16]
    if destination.exists():
        raise FileExistsError(f"Stored run already exists: {destination}")
    materialized = json.dumps(_json(result.inputs), sort_keys=True, separators=(",", ":")).encode()
    manifest = {
        "identity": {
            key: value
            for key, value in asdict(result.identity).items()
            if key != "history_sha256" or value is not None
        },
        "configuration": result.config.model_dump(mode="json"),
        "final_digest": result.final_digest.hex(),
        "wall_time_ns": result.wall_time_ns,
        "materialized_inputs_sha256": hashlib.sha256(materialized).hexdigest(),
        "rng": {"encoding": ENCODING_VERSION, "bit_generator": BIT_GENERATOR},
        "versions": {
            package: version(package) for package in ("fairdr", "numpy", "pydantic", "PyYAML")
        },
        "cap_violation_count": len(result.records.violations),
        "predictions": _predictions(result),
        "metrics_status": "provided" if metrics is not None else "not_computed",
        "attribution": (
            {"status": "not_computed"}
            if attribution is None
            else {
                "status": "provided",
                "window_ms": attribution.window_ms,
                "placebo_k": attribution.placebo_k,
                "shake_k": attribution.shake_k,
                "shake_kind": attribution.shake_kind,
                "dose_k": attribution.dose_k,
            }
        ),
    }
    with TemporaryDirectory(dir=root, prefix=".export-") as temporary:
        staging = Path(temporary).resolve()
        if staging.parent != root or destination.parent != root:
            raise ValueError("Run export must stay within the requested output root")
        _csv(staging / "transitions.csv", TransitionRecord, result.records.transitions)
        _csv(staging / "charges.csv", DirectCharge, result.records.charges)
        _csv(staging / "violations.csv", CapViolation, result.records.violations)
        _csv(staging / "observations.csv", JobObservation, result.observations)
        if metrics is not None:
            _csv(staging / "metrics.csv", TenantMetrics, metrics)
        if attribution is not None:
            _csv(staging / "attributions.csv", AttributionRecord, attribution.attributions)
            _csv(staging / "placebos.csv", PlaceboRecord, attribution.placebos)
            _csv(staging / "shakes.csv", ShakeRecord, attribution.shakes)
            _csv(staging / "dose_placebos.csv", DosePlaceboRecord, attribution.dose_placebos)
            _windows(staging / "windows.csv", attribution)
            _csv(staging / "waiting.csv", WaitingRecord, attribution.waiting)
        (staging / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        staging.rename(destination)
    return destination
