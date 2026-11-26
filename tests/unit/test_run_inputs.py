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
        {"ckpt_interval_ms": 0},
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


def test_builder_preserves_model_options_for_engine_capability_validation() -> None:
    value = config(
        power={"drain_empty_nodes": True},
        checkpoint={"interval_ms": 1000},
        engine={"resume_ramp_ms": 1},
    )
    inputs = build_engine_inputs(
        value, tuple(replace(job, ckpt_interval_ms=1000) for job in jobs()), ()
    )
    assert inputs.power.drain_empty_nodes
    assert inputs.resume_ramp_ms == 1
    assert {job.ckpt_interval_ms for job in inputs.jobs} == {1000}


@pytest.mark.parametrize(
    "name",
    [
        "fairdr",
        "throughput-greedy",
        "per-event-proportional",
        "hypp-cumulative-watts",
        "astraea-style",
        "round-robin-burden",
        "equal-cap",
        "random-victim",
        "themis-style",
        "hypp-no-memory",
        "hypp-daily-reset",
        "hypp-decayed",
        "horizon-planner",
        "horizon-planner-no-forecast",
        "least-debt-first",
        "water-filling",
    ],
)
def test_policy_factory_selects_existing_configured_class(name: str) -> None:
    value = config(policy={"name": name})
    inputs = build_engine_inputs(value, jobs(), ())
    assert build_policy(value, inputs.tenants, value.root_seed, inputs.events).name == name


@pytest.mark.parametrize("name", ["least-debt-first", "water-filling"])
def test_reference_policy_factories_take_the_configured_scoring(name: str) -> None:
    from fairdr.policies.limits import LeastDebtFirst, WaterFilling

    kind = LeastDebtFirst if name == "least-debt-first" else WaterFilling
    value = config(policy={"name": name, "scoring": {"eta": "4", "queue_aware": True}})
    inputs = build_engine_inputs(value, jobs(), ())
    assert build_policy(value, inputs.tenants, 0, inputs.events) == kind(value.policy.scoring)


def test_fixed_priority_factory_draws_tiers_from_the_tenant_tier_stream() -> None:
    from fairdr.policies.baselines import FixedPriority

    value = config(policy={"name": "fixed-priority"})
    inputs = build_engine_inputs(value, jobs(), ())
    policy = build_policy(value, inputs.tenants, 0, inputs.events)
    assert isinstance(policy, FixedPriority)
    assert [(tier.tenant, tier.tier) for tier in policy.tenant_tiers] == [("A", 2), ("B", 0)]
    root_one = build_policy(value, inputs.tenants, 1, inputs.events)
    assert isinstance(root_one, FixedPriority)
    assert [tier.tier for tier in root_one.tenant_tiers] == [1, 0]


def test_proportional_factory_materializes_seeded_event_orders_from_the_calendar() -> None:
    from fairdr.policies.baselines import EventOrder, PerEventProportional

    value = config(policy={"name": "per-event-proportional"}, horizon_ms=10_000_000)
    calendar = (
        CurtailmentEvent(2, 1_000_000, 2_000_000, 3_000_000, 100),
        CurtailmentEvent(1, 0, 500_000, 900_000, 100),
    )
    inputs = build_engine_inputs(value, jobs(), calendar)
    policy = build_policy(value, inputs.tenants, 0, inputs.events)
    assert isinstance(policy, PerEventProportional)
    # Pinned keys (tests/unit/test_rng.py): E1 A before B, E2 B before A.
    assert policy.event_orders == (EventOrder(1, ("A", "B")), EventOrder(2, ("B", "A")))


def test_the_forecast_arm_takes_each_events_reference_draw() -> None:
    from fairdr.policies.baselines import EventLoad, HorizonPlanner

    value = config(policy={"name": "horizon-planner"}, horizon_ms=10_000_000)
    calendar = (
        CurtailmentEvent(1, 0, 500_000, 900_000, 100),
        CurtailmentEvent(2, 1_000_000, 2_000_000, 3_000_000, 100),
    )
    inputs = build_engine_inputs(value, jobs(), calendar)
    planner = build_policy(value, inputs.tenants, 0, inputs.events, {1: 700, 2: 800})
    assert isinstance(planner, HorizonPlanner)
    assert planner.loads == (EventLoad(1, 700), EventLoad(2, 800))
    assert build_policy(value, inputs.tenants, 0, inputs.events).loads == ()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="event 2"):
        build_policy(value, inputs.tenants, 0, inputs.events, {1: 700})
