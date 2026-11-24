import json
import math
from fractions import Fraction
from pathlib import Path

import pytest

from fairdr.experiments.identity import make_run_identity
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.experiments.output import write_result
from fairdr.experiments.single import RunResult
from fairdr.metrics.api import TenantMetrics
from fairdr.model.records import SimRecords
from tests.unit.test_run_inputs import config, jobs


def result() -> RunResult:
    value = config()
    identity = make_run_identity(
        value, git_commit="a" * 40, lockfile=b"lock", inputs_sha256="b" * 64
    )
    return RunResult(
        value,
        build_engine_inputs(value, jobs(), ()),
        identity,
        SimRecords((), (), ()),
        (),
        b"x" * 32,
        100,
    )


def test_export_is_complete_lf_exact_and_does_not_overwrite(tmp_path: Path) -> None:
    value = result()
    folder = write_result(value, tmp_path, metrics=(TenantMetrics("A", 0, Fraction(1), None),))
    assert folder.name == value.identity.run_id[:16]
    assert {path.name for path in folder.iterdir()} == {
        "manifest.json",
        "transitions.csv",
        "charges.csv",
        "violations.csv",
        "observations.csv",
        "metrics.csv",
    }
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["identity"]["run_id"] == value.identity.run_id
    assert manifest["final_digest"] == (b"x" * 32).hex()
    assert "1/1" in (folder / "metrics.csv").read_text()
    assert all(b"\r\n" not in path.read_bytes() for path in folder.iterdir())
    with pytest.raises(FileExistsError):
        write_result(value, tmp_path)


def test_missing_metrics_are_explicit_not_fabricated_as_results(tmp_path: Path) -> None:
    folder = write_result(result(), tmp_path)
    assert not (folder / "metrics.csv").exists()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["metrics_status"] == "not_computed"


def test_an_undefined_bounded_slowdown_mean_exports_as_an_empty_cell(tmp_path: Path) -> None:
    rows = (
        TenantMetrics("A", 0, Fraction(1), Fraction(0)),
        TenantMetrics("C", 0, None, Fraction(0)),
    )
    folder = write_result(result(), tmp_path, metrics=rows)
    assert (folder / "metrics.csv").read_text(encoding="utf-8").splitlines() == [
        "tenant,direct_gpu_ms,mean_bounded_slowdown,attributed_slowdown",
        "A,0,1/1,0/1",
        "C,0,,0/1",
    ]


def test_manifest_records_the_prediction_scenario_and_its_accuracy(tmp_path: Path) -> None:
    from dataclasses import replace

    value = result()
    exact = json.loads((write_result(value, tmp_path / "a") / "manifest.json").read_text())
    assert exact["predictions"] == {
        "scenario": {"prediction_error": "0", "heavy_tail": False, "early_termination": False},
        "jobs": 2,
        "relative_rmse": 0.0,
        "within_100_percent": "1/1",
    }
    jobs = (replace(value.inputs.jobs[0], predicted_service_ms=30000), value.inputs.jobs[1])
    skewed = replace(value, inputs=replace(value.inputs, jobs=jobs))
    manifest = json.loads((write_result(skewed, tmp_path / "b") / "manifest.json").read_text())
    assert manifest["predictions"]["relative_rmse"] == math.sqrt(2)
    assert manifest["predictions"]["within_100_percent"] == "1/2"
