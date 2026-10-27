from dataclasses import replace
from typing import Any

import pytest

from fairdr.config import RunConfig
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.model.inputs import CurtailmentEvent, JobSpec


def config(**overrides: Any) -> RunConfig:
    raw = dict(
        topology={
            "tenants": [
                {"tenant": "B", "quota_gpus": 8, "node_ids": [1]},
                {"tenant": "A", "quota_gpus": 8, "node_ids": [0]},
            ]
        },
        power={"drain_empty_nodes": False},
        checkpoint={"interval_ms": None},
        horizon_ms=10000,
    )
    raw.update(overrides)
    return RunConfig.model_validate(raw)


def jobs() -> tuple[JobSpec, ...]:
    return (
        JobSpec(2, "B", "user", 1, 10000, 10000, 8, 1, None, 3600, 40000, 800, 0),
        JobSpec(1, "A", "user", 0, 10000, 10000, 4, 2, None, 3600, 40000, 800, 0),
    )


def test_builder_preserves_provenance_and_canonicalizes_partitions_and_jobs() -> None:
    inputs = build_engine_inputs(config(), jobs(), ())
    assert [tenant.tenant for tenant in inputs.tenants] == ["A", "B"]
    assert [node.node_id for node in inputs.nodes] == [0, 1]
    assert [job.job_id for job in inputs.jobs] == [1, 2]
    assert inputs.jobs[0].nodes == 2  # Recorded nodes do not impose placement constraints.
    assert inputs.power.host_w == 560
    assert inputs.events == ()


@pytest.mark.parametrize(
    "changes",
    [
        {"job_id": -1},
        {"gpus": 0},
        {"gpus": 9},
        {"tenant": "missing"},
        {"service_ms": 0},
        {"submit_ms": -1},
        {"predicted_service_ms": 0},
        {"active_power_frac_permille": 1001},
        {"active_power_frac_permille": 1},
    ],
)
def test_builder_rejects_invalid_jobs(changes: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        build_engine_inputs(config(), (replace(jobs()[0], **changes),), ())


def test_builder_rejects_duplicates_and_invalid_calendars() -> None:
    with pytest.raises(ValueError, match="unique"):
        build_engine_inputs(config(), (jobs()[0], jobs()[0]), ())
    with pytest.raises(ValueError):
        build_engine_inputs(config(), jobs(), (CurtailmentEvent(1, 100, 50, 1000, 0),))


@pytest.mark.parametrize(
    "options",
    [
        {"power": {"drain_empty_nodes": True}},
        {"engine": {"resume_ramp_ms": 1}},
        {"checkpoint": {"interval_ms": 1000}},
    ],
)
def test_unsupported_model_options_fail_explicitly(options: dict[str, Any]) -> None:
    with pytest.raises(NotImplementedError):
        build_engine_inputs(config(**options), jobs(), ())


@pytest.mark.parametrize(
    "name",
    [
        "fairdr",
        "throughput-greedy",
        "per-event-proportional",
        "hypp-cumulative-watts",
        "astraea-style",
        "round-robin-burden",
    ],
)
def test_policy_factory_selects_existing_configured_class(name: str) -> None:
    value = config(policy={"name": name})
    inputs = build_engine_inputs(value, jobs(), ())
    assert build_policy(value, inputs.tenants, value.root_seed).name == name


def test_fixed_priority_factory_reports_missing_shared_tier_helper() -> None:
    from importlib import import_module

    value = config(policy={"name": "fixed-priority"})
    inputs = build_engine_inputs(value, jobs(), ())
    try:
        import_module("fairdr.workload.attributes")
    except ModuleNotFoundError:
        with pytest.raises(NotImplementedError, match="tenant_tiers"):
            build_policy(value, inputs.tenants, value.root_seed)


def test_fixed_priority_factory_uses_owner_supplied_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from types import ModuleType

    from fairdr.policies.baselines import FixedPriority, TenantTier

    module = ModuleType("fairdr.workload.attributes")
    calls: list[tuple[int, tuple[str, ...]]] = []

    def tiers(root_seed: int, tenants: Any) -> tuple[TenantTier, ...]:
        calls.append((root_seed, tuple(tenants)))
        return (TenantTier("A", 2), TenantTier("B", 0))

    module.tenant_tiers = tiers  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    value = config(policy={"name": "fixed-priority"})
    inputs = build_engine_inputs(value, jobs(), ())
    policy = build_policy(value, inputs.tenants, 0)
    assert isinstance(policy, FixedPriority)
    assert calls == [(0, ("A", "B"))]
    assert [tier.tier for tier in policy.tenant_tiers] == [2, 0]
