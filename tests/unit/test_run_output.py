import csv
import json
import math
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from fairdr.config import FairDRConfig
from fairdr.experiments.attribution import AttributionResult, run_attribution
from fairdr.experiments.identity import make_run_identity
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.experiments.output import write_result
from fairdr.experiments.single import RunResult
from fairdr.metrics.api import TenantMetrics
from fairdr.model.records import SimRecords
from fairdr.policies.baselines import ThroughputGreedy
from tests.fixtures.toys import toy1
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
        "tenant,direct_gpu_ms,mean_bounded_slowdown,attributed_slowdown,fair_share_slowdown",
        "A,0,1/1,0/1,",
        "C,0,,0/1,",
    ]


def test_manifest_records_the_prediction_scenario_and_its_accuracy(tmp_path: Path) -> None:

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


def _toy_run() -> tuple[RunResult, AttributionResult]:
    inputs = toy1()
    forked = run_attribution(
        inputs, ThroughputGreedy(FairDRConfig(eta=Decimal(0))), window_ms=720 * 60_000
    )
    value = result()
    return (
        replace(
            value,
            records=forked.records,
            observations=forked.observations,
            final_digest=forked.final_digest,
        ),
        forked,
    )


def test_attribution_exports_its_rows_windows_and_settings(tmp_path: Path) -> None:
    value, forked = _toy_run()
    folder = write_result(value, tmp_path, attribution=forked)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["attribution"] == {
        "status": "provided",
        "window_ms": 720 * 60_000,
        "placebo_k": 0,
        "shake_k": 0,
        "shake_kind": "hold",
        "dose_k": 0,
    }
    with (folder / "attributions.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
    assert reader.fieldnames == [
        "event_id",
        "job_id",
        "tenant",
        "window_end_ms",
        "attributed_ms",
        "direct_ms",
        "indirect_ms",
        "residual_ms",
    ]
    columns = ("job_id", "attributed_ms", "direct_ms", "indirect_ms", "residual_ms")
    assert [tuple(r[c] for c in columns) for r in rows] == [
        ("1", "0", "0", "0", "0"),
        ("2", "0", "0", "0", "0"),
        ("3", "3780000", "3780000", "0", "0"),
        ("4", "3780000", "3600000", "180000", "0"),
    ]
    with (folder / "windows.csv").open(encoding="utf-8", newline="") as stream:
        (window,) = list(csv.DictReader(stream))
    assert (window["cut_ms"], window["window_end_ms"], window["clipped"]) == (
        "2400000",
        "49800000",
        "false",
    )
    assert window["counterfactual_digest"] == forked.windows[0].counterfactual_digest.hex()
    assert (folder / "placebos.csv").read_text(encoding="utf-8").startswith("event_id,tenant,")
    assert (window["shaken_pairs"], window["shake_digests"]) == ("{}", "[]")
    assert (folder / "shakes.csv").read_text(encoding="utf-8").splitlines() == [
        "event_id,tenant,branch,held_job_id,hold_start_ms,indirect_gpu_ms"
    ]
    assert (folder / "dose_placebos.csv").read_text(encoding="utf-8").splitlines() == [
        "event_id,tenant,branch,held_job_id,statistic_gpu_ms,hold_offset_ms,hold_ms"
    ]


def test_a_placebo_with_another_hold_length_is_not_exported(tmp_path: Path) -> None:
    value, forked = _toy_run()
    with pytest.raises(ValueError, match="1 s hold"):
        write_result(value, tmp_path, attribution=replace(forked, placebo_hold_ms=60_000))


def test_an_attribution_from_another_run_is_refused(tmp_path: Path) -> None:
    _, forked = _toy_run()
    with pytest.raises(ValueError, match="different run"):
        write_result(result(), tmp_path, attribution=forked)
    folder = write_result(_toy_run()[0], tmp_path)
    assert json.loads((folder / "manifest.json").read_text())["attribution"] == {
        "status": "not_computed"
    }
