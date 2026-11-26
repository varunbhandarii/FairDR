from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from fairdr.config import RunConfig, SweepConfig, WorkloadConfig, load_sweep
from fairdr.experiments.identity import make_run_identity, sweep_digest

BASE = {"topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]}}


def run_id(config: RunConfig) -> str:
    return make_run_identity(
        config, git_commit="a" * 40, lockfile=b"lock", inputs_sha256="b" * 64
    ).run_id


def test_a_fixed_attribution_window_enters_identity_only_with_events() -> None:
    baseline = RunConfig.model_validate(BASE)
    assert baseline.attribution.window_ms is None
    event = {"event_id": 1, "notice_ms": 0, "start_ms": 1, "end_ms": 2, "target_w": 0}
    curtailed = RunConfig.model_validate({**BASE, "events": [event]})
    twelve = RunConfig.model_validate(
        {**BASE, "events": [event], "attribution": {"window_ms": 43_200_000}}
    )
    assert run_id(twelve) != run_id(curtailed)
    # Without events no window exists: the setting does not split identical runs.
    quiet = RunConfig.model_validate({**BASE, "attribution": {"window_ms": 43_200_000}})
    assert run_id(quiet) == run_id(baseline)
    sweep = SweepConfig.model_validate({"base": BASE, "seeds": [0]})
    fixed = SweepConfig.model_validate(
        {"base": {**BASE, "attribution": {"window_ms": 43_200_000}}, "seeds": [0]}
    )
    assert sweep_digest(sweep) != sweep_digest(fixed)
    with pytest.raises(ValidationError):
        RunConfig.model_validate({**BASE, "attribution": {"window_ms": -1}})


def test_defaults_preserve_existing_identity_and_prediction_settings_enter_identity() -> None:
    baseline = RunConfig.model_validate(BASE)
    assert run_id(baseline) == "a1ca849922d63f6a3b1eeea290e61b2abe14c1ce72b6c54d041cab5108f9823b"
    ids = {
        run_id(RunConfig.model_validate({**BASE, "workload": workload}))
        for workload in (
            {"prediction_error": "0.25"},
            {"heavy_tail": True},
            {"early_termination": True},
        )
    }
    assert len(ids) == 3
    assert run_id(baseline) not in ids


@pytest.mark.parametrize("value", [True, "NaN", "Infinity", "-0.10", "0.75"])
def test_prediction_error_rejects_unregistered_levels_and_non_numbers(value: object) -> None:
    with pytest.raises(ValidationError):
        WorkloadConfig.model_validate({"prediction_error": value})


def test_grid_expansion_binds_sweep_and_workload_identity() -> None:
    sweep = SweepConfig.model_validate(
        {
            "base": BASE,
            "seeds": [1, 0],
            "grid": {
                "policy.scoring.queue_aware": [False, True],
                "workload.prediction_error": ["0.25", "1.0"],
            },
        }
    )
    expanded = tuple(sweep.expand())
    assert len(expanded) == 8
    assert len({run_id(config) for config in expanded}) == 8
    assert {config.root_seed for config in expanded} == {0, 1}
    assert {config.workload.prediction_error for config in expanded} == {
        Decimal("0.25"),
        Decimal(1),
    }
    assert all(config.sweep_sha256 == sweep_digest(sweep) for config in expanded)
    with pytest.raises(ValidationError):
        sweep.grid[0].values = ()


def test_sweep_digest_normalizes_equivalent_grid_order_and_decimal_spelling() -> None:
    def digest(seeds: list[int], levels: list[str]) -> str:
        return sweep_digest(
            SweepConfig.model_validate(
                {"base": BASE, "seeds": seeds, "grid": {"workload.prediction_error": levels}}
            )
        )

    assert digest([0, 1], [".25", "1"]) == digest([1, 0], ["1.0", "0.250"])
    assert digest([0, 1], [".25", "1"]) != digest([0, 1], [".25"])


@pytest.mark.parametrize(
    "override",
    [
        {"seeds": []},
        {"seeds": [0, 0]},
        {"seeds": [True]},
        {"grid": {"unknown.path": [1]}},
        {"grid": {"policy": [1]}},
        {"grid": {"root_seed": [1]}},
        {"grid": {"workload.prediction_error": [".25", "0.25"]}},
        {"grid": {"power.drain_empty_nodes": [1]}},
        {"grid": {"power.host_w": []}},
    ],
)
def test_invalid_sweep_axes_are_rejected(override: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SweepConfig.model_validate({"base": BASE, "seeds": [0], **override})


def test_yaml_sweep_supports_seed_only_and_rejects_duplicate_axes(tmp_path: Path) -> None:
    path = tmp_path / "sweep.yaml"
    raw = (
        "base:\n  topology:\n    tenants: [{tenant: A, quota_gpus: 8, node_ids: [0]}]\n"
        "seeds: [0, 1]\n"
    )
    path.write_text(raw, encoding="utf-8")
    assert len(tuple(load_sweep(path).expand())) == 2
    path.write_text(raw + "grid:\n  power.host_w: [560]\n  power.host_w: [900]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_sweep(path)


@pytest.mark.parametrize(
    "grid",
    [
        {"power.bare_idle_w": [30, 50], "power.allocated_idle_w": [40, 60]},
        {
            "policy.scoring.residual_window": [8, 32],
            "policy.scoring.residual_min_samples": [8, 16],
        },
    ],
)
def test_loading_rejects_a_grid_with_any_invalid_combination(grid: dict[str, list[int]]) -> None:
    with pytest.raises(ValidationError, match="Invalid sweep combination"):
        SweepConfig.model_validate({"base": BASE, "seeds": [0, 1], "grid": grid})


def test_expansion_is_a_validated_tuple_in_seed_then_axis_order() -> None:
    sweep = SweepConfig.model_validate(
        {"base": BASE, "seeds": [1, 0], "grid": {"power.host_w": [900, 560]}}
    )
    runs = sweep.expand()
    assert isinstance(runs, tuple)
    assert [(run.root_seed, run.power.host_w) for run in runs] == [
        (0, 900),
        (0, 560),
        (1, 900),
        (1, 560),
    ]
    assert runs == sweep.expand()


def test_sweep_base_keeps_the_default_seed() -> None:
    with pytest.raises(ValidationError, match="root_seed"):
        SweepConfig.model_validate({"base": {**BASE, "root_seed": 5}, "seeds": [0]})


def test_decimal_spelling_never_changes_sweep_or_run_identity() -> None:
    def digest(values: list[str]) -> str:
        return sweep_digest(
            SweepConfig.model_validate(
                {"base": BASE, "seeds": [0], "grid": {"policy.scoring.eta": values}}
            )
        )

    def scoring(**values: str) -> RunConfig:
        return RunConfig.model_validate({**BASE, "policy": {"scoring": values}})

    assert digest(["1", "2"]) == digest(["1.0", "2.00"])
    spelled = scoring(eta="1.0", lambda_per_gpu_ms="0.0000010", residual_threshold="0.250")
    assert run_id(spelled) == run_id(RunConfig.model_validate(BASE))
    assert (
        spelled.model_dump(mode="json")["policy"]["scoring"]
        == RunConfig.model_validate(BASE).model_dump(mode="json")["policy"]["scoring"]
    )
