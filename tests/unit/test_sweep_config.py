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
