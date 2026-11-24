"""Workload prediction scenarios are materialized from the run configuration's workload."""

import csv
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fairdr.config import PREDICTION_ERROR_LEVELS, RunConfig, WorkloadConfig
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.attributes import scenario_predicted_service_ms, within_100_percent_share

COLUMNS = [
    "job_id",
    "tenant",
    "user",
    "submit_ms",
    "service_ms",
    "gpus",
    "recorded_nodes",
    "carry_over",
    "state",
]
TOPOLOGY = {"gpus_per_node": 8, "tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]}


def write_slice(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerow([42, "A", "u", 1000, 10000, 1, 1, "false", "COMPLETED"])
        writer.writerow([43, "A", "u", 2000, 20000, 1, 1, "false", "CANCELLED"])
    return path


@pytest.mark.parametrize("level", PREDICTION_ERROR_LEVELS)
def test_every_level_gives_positive_integer_predictions_and_zero_is_exact(level: Decimal) -> None:
    predicted = scenario_predicted_service_ms(42, 10000, 1, WorkloadConfig(prediction_error=level))
    assert isinstance(predicted, int)
    assert predicted > 0
    assert (predicted == 10000) is (level == 0)


def test_predictions_do_not_depend_on_call_order() -> None:
    workload = WorkloadConfig(prediction_error=Decimal("0.5"))
    forward = {job: scenario_predicted_service_ms(job, 10000, 7, workload) for job in (11, 22, 33)}
    reverse = {job: scenario_predicted_service_ms(job, 10000, 7, workload) for job in (33, 22, 11)}
    assert forward == reverse


def test_heavy_tail_rejects_a_separate_error_level() -> None:
    assert WorkloadConfig(heavy_tail=True).prediction_error == 0
    with pytest.raises(ValidationError, match="heavy-tail"):
        WorkloadConfig(heavy_tail=True, prediction_error=Decimal("0.5"))


def test_run_configuration_workload_reaches_the_adapter(tmp_path: Path) -> None:
    workload = {"prediction_error": "0.5", "early_termination": True}
    config = RunConfig.model_validate({"root_seed": 7, "topology": TOPOLOGY, "workload": workload})
    jobs = HeliosSliceAdapter.for_config(config).load(
        write_slice(tmp_path / "jobs.csv"), root_seed=7
    )
    assert [job.predicted_service_ms for job in jobs] == [
        scenario_predicted_service_ms(42, 10000, 7, config.workload, "COMPLETED"),
        scenario_predicted_service_ms(43, 20000, 7, config.workload, "CANCELLED"),
    ]
    assert all(job.predicted_service_ms != job.service_ms for job in jobs)


def test_single_run_command_materializes_configured_predictions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.run_single as command

    monkeypatch.chdir(tmp_path)
    write_slice(tmp_path / "data" / "jobs.csv")
    document = {
        "workload_path": "data/jobs.csv",
        "topology": TOPOLOGY,
        "power": {"drain_empty_nodes": False},
        "checkpoint": {"interval_ms": None},
        "workload": {"prediction_error": "0.25"},
    }
    (tmp_path / "run.yaml").write_text(yaml.safe_dump(document), encoding="utf-8")
    seen: dict[str, Any] = {}

    def run(config: RunConfig, jobs: Any, events: Any) -> str:
        seen.update(config=config, jobs=jobs)
        return "result"

    monkeypatch.setattr(command, "run", run)
    monkeypatch.setattr(command, "write_result", lambda result, root: tmp_path / "out")
    monkeypatch.setattr(sys, "argv", ["run_single.py", "--config", "run.yaml", "--reference"])
    command.main()
    workload = WorkloadConfig(prediction_error=Decimal("0.25"))
    assert seen["config"].workload == workload
    assert [job.predicted_service_ms for job in seen["jobs"]] == [
        scenario_predicted_service_ms(42, 10000, 0, workload),
        scenario_predicted_service_ms(43, 20000, 0, workload, "CANCELLED"),
    ]


def test_accuracy_metric_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        within_100_percent_share([])
    with pytest.raises(ValueError):
        within_100_percent_share([(0, 100)])


def test_accuracy_metric() -> None:
    assert within_100_percent_share([(100, 100), (100, 300)]) == 0.5
