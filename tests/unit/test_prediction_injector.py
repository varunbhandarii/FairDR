import pytest

from fairdr.workload.attributes import (
    scenario_predicted_service_ms,
    within_100_percent_share,
)


@pytest.mark.parametrize("error_percent", [0, 10, 25, 50, 100])
def test_supported_prediction_error_levels(error_percent):
    actual = 10000

    predicted = scenario_predicted_service_ms(
        job_id=42,
        service_ms=actual,
        root_seed=1,
        error_percent=error_percent,
    )

    assert isinstance(predicted, int)
    assert predicted > 0

    if error_percent == 0:
        assert predicted == actual


@pytest.mark.parametrize("error_percent", [-1, 5, 20, 75, 101])
def test_unsupported_prediction_error_levels(error_percent):
    with pytest.raises(ValueError, match="error_percent"):
        scenario_predicted_service_ms(
            job_id=42,
            service_ms=10000,
            root_seed=1,
            error_percent=error_percent,
        )


def test_prediction_is_independent_of_call_order():
    jobs = [11, 22, 33, 44]

    forward = {job: scenario_predicted_service_ms(job, 10000, 7, 50) for job in jobs}

    reverse = {job: scenario_predicted_service_ms(job, 10000, 7, 50) for job in reversed(jobs)}

    assert forward == reverse


@pytest.mark.parametrize("state", ["CANCELLED", "FAILED"])
def test_early_termination_is_deterministic(state):
    first = scenario_predicted_service_ms(42, 10000, 1, 50, state)
    second = scenario_predicted_service_ms(42, 10000, 1, 50, state)

    assert first == second
    assert first > 0


def test_accuracy_metric_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        within_100_percent_share([])

    with pytest.raises(ValueError):
        within_100_percent_share([(0, 100)])


def test_oracle_and_determinism():
    assert scenario_predicted_service_ms(42, 10000, 1, 0, "FAILED") == 10000
    assert scenario_predicted_service_ms(42, 10000, 1, 50) == scenario_predicted_service_ms(
        42, 10000, 1, 50
    )


def test_early_termination_increases_estimate():
    normal = scenario_predicted_service_ms(42, 10000, 1, 50)
    cancelled = scenario_predicted_service_ms(42, 10000, 1, 50, "CANCELLED")
    assert cancelled >= normal


def test_accuracy_metric():
    assert within_100_percent_share([(100, 100), (100, 300)]) == 0.5


def test_prediction_error_config_reaches_adapter(tmp_path):
    """A validated run configuration controls workload predictions."""
    import csv

    from fairdr.config import RunConfig
    from fairdr.workload.adapter import HeliosSliceAdapter

    workload_path = tmp_path / "jobs.csv"

    with workload_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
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
        )
        writer.writerow([42, "tenantA", "user1", 1000, 10000, 1, 1, "false", "COMPLETED"])

    config = RunConfig.model_validate(
        {
            "root_seed": 7,
            "prediction_error_percent": 50,
            "topology": {
                "gpus_per_node": 8,
                "tenants": [
                    {
                        "tenant": "tenantA",
                        "quota_gpus": 8,
                        "node_ids": [0],
                    }
                ],
            },
        }
    )

    adapter = HeliosSliceAdapter(
        quotas={"tenantA": 8},
        checkpoint=config.checkpoint,
        prediction_error_percent=config.prediction_error_percent,
    )

    jobs = adapter.load(workload_path, root_seed=config.root_seed)

    assert len(jobs) == 1
    assert jobs[0].predicted_service_ms == scenario_predicted_service_ms(42, 10000, 7, 50)
