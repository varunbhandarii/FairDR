from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest
from pydantic import ValidationError

from fairdr.config import FairDRConfig, RunConfig, load_config
from fairdr.experiments.identity import canonical_config, make_run_identity

BASE = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
COMMIT = "a" * 40
INPUTS = "0" * 64


def test_yaml_defaults_are_canonical_and_nested_models_are_frozen() -> None:
    config = load_config(BASE)
    minimal = RunConfig.model_validate({"topology": config.topology.model_dump()})
    assert canonical_config(config) == canonical_config(minimal)
    with pytest.raises(ValidationError):
        config.power.host_w = 0  # pyright: ignore[reportAttributeAccessIssue]
    assert isinstance(config.topology.tenants, tuple)
    assert isinstance(config.topology.tenants[0].node_ids, tuple)


@pytest.mark.parametrize(
    "change",
    [
        {"typo": 1},
        {"power": {"host_watts": 560}},
        {"power": {"host_w": 0.5}},
        {"root_seed": True},
        {"policy": {"scoring": {"eta": float("nan")}}},
        {"policy": {"scoring": {"eta": -1}}},
        {"policy": {"scoring": {"eta": True}}},
        {"policy": {"scoring": {"residual_window": 3}}},
        {"policy": {"name": "unknown-policy"}},
        {"checkpoint": {"interval_ms": 0}},
        {"power": {"allocated_idle_w": 350}},
        {"workload_path": "C:\\data\\jobs.csv"},
        {"workload_path": "../jobs.csv"},
        {"workload_path": "."},
    ],
)
def test_invalid_configuration_is_rejected(change: dict[str, object]) -> None:
    raw = load_config(BASE).model_dump()
    raw.update(change)
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw)


def test_duplicate_yaml_keys_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "duplicate.yaml"
    path.write_text(BASE.read_text(encoding="utf-8") + "\nroot_seed: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_config(path)


def test_yaml_cannot_construct_python_objects(tmp_path: Path) -> None:
    import yaml

    path = tmp_path / "unsafe.yaml"
    path.write_text("!!python/object:object {}", encoding="utf-8")
    with pytest.raises(yaml.constructor.ConstructorError):
        load_config(path)


@pytest.mark.parametrize("quota,nodes", [(7, [0]), (16, [0, 0]), (8, [1])])
def test_invalid_partitions_are_rejected(quota: int, nodes: list[int]) -> None:
    raw = load_config(BASE).model_dump()
    raw["topology"]["tenants"][0].update(quota_gpus=quota, node_ids=nodes)
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw)


@pytest.mark.parametrize(
    "events",
    [
        [(1, 0, 10, 20), (2, 19, 30, 40)],
        [(1, 0, 10, 20), (1, 20, 30, 40)],
        [(1, 11, 10, 20)],
        [(1, 0, 20, 20)],
        [(1, 0, 10, 3_000_000_000)],
    ],
)
def test_invalid_calendar_is_rejected(events: list[tuple[int, int, int, int]]) -> None:
    raw = load_config(BASE).model_dump()
    raw["events"] = [
        dict(event_id=i, notice_ms=n, start_ms=s, end_ms=e, target_w=0) for i, n, s, e in events
    ]
    with pytest.raises(ValidationError):
        RunConfig.model_validate(raw)


def test_zero_notice_and_touching_event_intervals_are_allowed() -> None:
    raw = load_config(BASE).model_dump()
    raw["events"] = [
        dict(event_id=0, notice_ms=0, start_ms=0, end_ms=10, target_w=0),
        dict(event_id=1, notice_ms=10, start_ms=10, end_ms=20, target_w=0),
    ]
    assert len(RunConfig.model_validate(raw).events) == 2


def test_identity_tracks_code_and_lock_and_is_immutable() -> None:
    config = load_config(BASE)
    identity = make_run_identity(
        config, git_commit=COMMIT, lockfile=b"lock-a", inputs_sha256=INPUTS
    )
    assert identity != make_run_identity(
        config, git_commit="b" * 40, lockfile=b"lock-a", inputs_sha256=INPUTS
    )
    assert identity != make_run_identity(
        config, git_commit=COMMIT, lockfile=b"lock-b", inputs_sha256=INPUTS
    )
    with pytest.raises(FrozenInstanceError):
        identity.run_id = "other"  # pyright: ignore[reportAttributeAccessIssue]
    for commit in ("abc123", "G" * 40, "a" * 41):
        with pytest.raises(ValueError, match="commit"):
            make_run_identity(config, git_commit=commit, lockfile=b"lock", inputs_sha256=INPUTS)
    with pytest.raises(ValueError, match="empty"):
        make_run_identity(config, git_commit=COMMIT, lockfile=b"", inputs_sha256=INPUTS)


def test_identity_tracks_inputs_and_ignores_listing_order() -> None:
    raw = {
        "topology": {
            "tenants": [
                {"tenant": "A", "quota_gpus": 8, "node_ids": [0]},
                {"tenant": "B", "quota_gpus": 8, "node_ids": [1]},
            ]
        },
        "events": [
            dict(event_id=0, notice_ms=0, start_ms=0, end_ms=10, target_w=0),
            dict(event_id=1, notice_ms=10, start_ms=10, end_ms=20, target_w=0),
        ],
    }
    config = RunConfig.model_validate(raw)
    reordered = RunConfig.model_validate(
        {
            "topology": {"tenants": list(reversed(raw["topology"]["tenants"]))},
            "events": list(reversed(raw["events"])),
        }
    )
    assert canonical_config(config) == canonical_config(reordered)
    identity = make_run_identity(config, git_commit=COMMIT, lockfile=b"lock", inputs_sha256=INPUTS)
    other_inputs = make_run_identity(
        config, git_commit=COMMIT, lockfile=b"lock", inputs_sha256="1" * 64
    )
    assert identity.run_id != other_inputs.run_id
    for bad in ("", "0" * 63, "G" * 64):
        with pytest.raises(ValueError, match="inputs_sha256"):
            make_run_identity(config, git_commit=COMMIT, lockfile=b"lock", inputs_sha256=bad)


@pytest.mark.parametrize("name", ["", "a b", "a|b", "vcé"])
def test_tenant_names_must_be_valid_rng_entity_ids(name: str) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(
            {"topology": {"tenants": [{"tenant": name, "quota_gpus": 8, "node_ids": [0]}]}}
        )


@pytest.mark.parametrize("nodes", [[1, 0], [0, 0]])
def test_node_ids_are_listed_once_in_increasing_order(nodes: list[int]) -> None:
    with pytest.raises(ValidationError):
        RunConfig.model_validate(
            {"topology": {"tenants": [{"tenant": "A", "quota_gpus": 16, "node_ids": nodes}]}}
        )


def test_signed_zero_scoring_parameters_share_one_identity() -> None:
    negative = FairDRConfig.model_validate({"eta": "-0", "lambda_per_gpu_ms": "-0.0"})
    positive = FairDRConfig.model_validate({"eta": "0", "lambda_per_gpu_ms": "0"})
    assert negative.model_dump() == positive.model_dump()
