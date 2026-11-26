"""Builders for materialized engine inputs and configured policies."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from fairdr.config import RunConfig
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import NodeSpec, PowerModelSpec
from fairdr.policies import baselines
from fairdr.policies.admission import AdmissionAwareFairDR
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.common import _require_int
from fairdr.policies.fairdr import FairDR
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.attributes import event_tenant_orders, tenant_tiers


def build_engine_inputs(
    config: RunConfig, jobs: Sequence[JobSpec], events: Sequence[CurtailmentEvent]
) -> EngineInputs:
    """Preserve configured inputs; the engine validates its supported model capabilities."""
    effective = config.model_dump()
    effective["events"] = [asdict(event) for event in events]
    RunConfig.model_validate(effective)
    tenants = tuple(
        TenantSpec(tenant.tenant, tenant.quota_gpus, tenant.node_ids)
        for tenant in sorted(config.topology.tenants, key=lambda t: t.tenant.encode("utf-8"))
    )
    quotas = {tenant.tenant: tenant.quota_gpus for tenant in tenants}
    ids: set[int] = set()
    for job in jobs:
        _require_int("job_id", job.job_id)
        if job.job_id in ids:
            raise ValueError("Job IDs must be unique")
        ids.add(job.job_id)
        if job.tenant not in quotas:
            raise ValueError("Job names an unknown tenant")
        for name in ("gpus", "nodes", "service_ms", "predicted_service_ms"):
            _require_int(name, getattr(job, name), minimum=1)
        for name in ("submit_ms", "ckpt_stall_ms", "restore_ms", "priority_tier"):
            _require_int(name, getattr(job, name))
        if job.ckpt_interval_ms is not None:
            _require_int("ckpt_interval_ms", job.ckpt_interval_ms, minimum=1)
        if job.scheduler_estimate_ms is not None:
            _require_int("scheduler_estimate_ms", job.scheduler_estimate_ms, minimum=1)
        _require_int("active_power_frac_permille", job.active_power_frac_permille, minimum=1)
        if job.gpus > quotas[job.tenant] or job.active_power_frac_permille > 1000:
            raise ValueError("Job GPU demand or active power exceeds its model limit")
        active_w = (config.power.gpu_tdp_w * job.active_power_frac_permille + 999) // 1000
        if active_w < config.power.allocated_idle_w or job.priority_tier > 2:
            raise ValueError("Active draw must cover allocated idle and tiers must be in 0..2")
    nodes = tuple(
        NodeSpec(node_id, tenant.tenant, config.topology.gpus_per_node)
        for tenant in tenants
        for node_id in tenant.node_ids
    )
    power = PowerModelSpec(**config.power.model_dump())
    return EngineInputs(
        tuple(sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))),
        tenants,
        nodes,
        power,
        tuple(sorted(events, key=lambda event: (event.notice_ms, event.event_id))),
        config.engine.resume_ramp_ms,
        config.horizon_ms,
        config.engine.dispatch,
        config.engine.deferred_backfill,
    )


def build_policy(
    config: RunConfig,
    tenants: Sequence[TenantSpec],
    root_seed: int,
    events: Sequence[CurtailmentEvent],
    reference_draws: Mapping[int, int] | None = None,
) -> CurtailmentPolicy[Any]:
    """Construct a configured policy. Seeded construction parameters (fixed-priority tiers,
    per-event tenant orders) are materialized here, before time zero, from the run's tenants,
    root seed and event calendar. ``reference_draws`` maps event IDs to the calibrated
    calendar's reference draw (``P_ref``); only the horizon planner's forecast arm reads it.
    Given, it must cover every event; without it the forecast arm has the calendar but no
    load forecast and projects later draw from the live jobs."""
    _require_int("root_seed", root_seed)
    scoring = config.policy.scoring
    names = tuple(tenant.tenant for tenant in tenants)
    match config.policy.name:
        case "fairdr":
            return (
                AdmissionAwareFairDR(scoring) if config.policy.admission_aware else FairDR(scoring)
            )
        case "throughput-greedy":
            return baselines.ThroughputGreedy(scoring)
        case "per-event-proportional":
            return baselines.PerEventProportional(
                scoring,
                event_tenant_orders(root_seed, names, (event.event_id for event in events)),
            )
        case "hypp-cumulative-watts":
            return baselines.HyPPCumulativeWatts(scoring)
        case "astraea-style":
            return baselines.AstraeaStyle()
        case "round-robin-burden":
            return baselines.RoundRobinBurden()
        case "equal-cap":
            return baselines.EqualCapByEntitlement(
                scoring,
                event_tenant_orders(root_seed, names, (event.event_id for event in events)),
            )
        case "random-victim":
            return baselines.RandomVictim(
                event_tenant_orders(root_seed, names, (event.event_id for event in events))
            )
        case "themis-style":
            return baselines.ThemisStyle(scoring)
        case "hypp-no-memory":
            return baselines.HyPPCumulativeWatts(scoring, "none")
        case "hypp-daily-reset":
            return baselines.HyPPCumulativeWatts(scoring, "day")
        case "hypp-decayed":
            return baselines.HyPPCumulativeWatts(scoring, "decay")
        case "horizon-planner":
            if reference_draws is None:
                return baselines.HorizonPlanner(scoring, True, tuple(events))
            missing = [event.event_id for event in events if event.event_id not in reference_draws]
            if missing:
                raise ValueError(
                    "The horizon planner's forecast needs each event's reference draw "
                    f"(the calendar's P_ref); event {missing[0]} has none"
                )
            loads = tuple(
                baselines.EventLoad(event.event_id, reference_draws[event.event_id])
                for event in events
            )
            return baselines.HorizonPlanner(scoring, True, tuple(events), loads=loads)
        case "horizon-planner-no-forecast":
            return baselines.HorizonPlanner(scoring, False)
        case "least-debt-first":
            return LeastDebtFirst(scoring)
        case "water-filling":
            return WaterFilling(scoring)
        case "fixed-priority":
            return baselines.FixedPriority(tenant_tiers(root_seed, names))
