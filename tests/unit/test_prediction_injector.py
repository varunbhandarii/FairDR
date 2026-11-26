"""Workload prediction scenarios are materialized from the run configuration's workload."""

import csv
import math
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fairdr.config import PREDICTION_ERROR_LEVELS, RunConfig, WorkloadConfig
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.attributes import (
    early_termination_fraction,
    prediction_accuracy,
    scenario_predicted_service_ms,
)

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

    def run(config: RunConfig, jobs: Any, events: Any, **_: Any) -> str:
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


S = 3_600_000
EARLY = WorkloadConfig(early_termination=True)


@pytest.mark.parametrize(
    ("error", "predicted"),
    [("0.1", 4_038_997), ("0.25", 4_696_963), ("0.5", 5_684_886), ("1", 6_932_579)],
)
def test_levels_reproduce_the_pinned_vectors(error: str, predicted: int) -> None:
    workload = WorkloadConfig(prediction_error=Decimal(error))
    assert scenario_predicted_service_ms(1, S, 0, workload) == predicted


@pytest.mark.parametrize("state", ["CANCELLED", "FAILED"])
def test_early_termination_divides_true_service_by_the_pinned_fraction(state: str) -> None:
    assert early_termination_fraction(1, 0) == 0.728046223243014
    assert scenario_predicted_service_ms(1, S, 0, EARLY, state) == 4_944_741


@pytest.mark.parametrize("state", ["COMPLETED", "TIMEOUT", "NODE_FAIL"])
def test_early_termination_leaves_other_states_on_the_configured_level(state: str) -> None:
    quarter = WorkloadConfig(prediction_error=Decimal("0.25"), early_termination=True)
    assert scenario_predicted_service_ms(1, S, 0, EARLY, state) == S
    assert scenario_predicted_service_ms(1, S, 0, quarter, state) == 4_696_963


def test_early_termination_only_overestimates_within_its_range() -> None:
    for job_id in range(1, 400):
        fraction = early_termination_fraction(job_id, 3)
        assert 0.05 <= fraction < 1
        predicted = scenario_predicted_service_ms(job_id, S, 3, EARLY, "CANCELLED")
        assert S <= predicted <= 20 * S


def test_heavy_tail_uses_the_pinned_mixture_draws() -> None:
    heavy = WorkloadConfig(heavy_tail=True)
    # venus:61 draws 286 from pred.mix (relative error 1.50); venus:1 draws 3808 (0.25).
    assert scenario_predicted_service_ms(61, S, 0, heavy) == 40_063_036
    assert scenario_predicted_service_ms(1, S, 0, heavy) == 4_696_963
    both = WorkloadConfig(heavy_tail=True, early_termination=True)
    assert scenario_predicted_service_ms(61, S, 0, both, "CANCELLED") == 21_801_573
    shares = [
        scenario_predicted_service_ms(job_id, S, 0, heavy)
        != scenario_predicted_service_ms(
            job_id, S, 0, WorkloadConfig(prediction_error=Decimal("0.25"))
        )
        for job_id in range(1, 2001)
    ]
    assert 0.03 < sum(shares) / len(shares) < 0.07


def test_prediction_accuracy_is_exact_where_it_can_be() -> None:
    accuracy = prediction_accuracy([(100, 100), (100, 300)])
    assert accuracy.jobs == 2
    assert accuracy.within_100_percent == Fraction(1, 2)
    assert accuracy.relative_rmse == math.sqrt(2)
    with pytest.raises(ValueError):
        prediction_accuracy([])
    with pytest.raises(ValueError):
        prediction_accuracy([(0, 100)])
