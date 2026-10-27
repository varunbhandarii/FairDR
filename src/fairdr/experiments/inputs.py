"""Builders for materialized engine inputs and configured policies."""

from collections.abc import Sequence
from dataclasses import asdict
from importlib import import_module
from typing import Any

from fairdr.config import RunConfig
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import NodeSpec, PowerModelSpec
from fairdr.policies import baselines
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.common import _require_int
from fairdr.policies.fairdr import FairDR


def build_engine_inputs(
    config: RunConfig, jobs: Sequence[JobSpec], events: Sequence[CurtailmentEvent]
) -> EngineInputs:
    """Build inputs from configured partitions; use the supplied calendar unchanged."""
    if config.power.drain_empty_nodes:
        raise NotImplementedError("Node draining is not implemented")
    if config.engine.resume_ramp_ms:
        raise NotImplementedError("Resume ramps are not implemented")
    if config.checkpoint.interval_ms is not None or any(
        job.ckpt_interval_ms is not None for job in jobs
    ):
        raise NotImplementedError(
            "Periodic checkpoints are not implemented; disable their interval"
        )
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
    )


def build_policy(
    config: RunConfig, tenants: Sequence[TenantSpec], root_seed: int
) -> CurtailmentPolicy[Any]:
    """Construct a configured policy; fixed-priority tiers use the shared attribute helper."""
    _require_int("root_seed", root_seed)
    scoring = config.policy.scoring
    match config.policy.name:
        case "fairdr":
            return FairDR(scoring)
        case "throughput-greedy":
            return baselines.ThroughputGreedy(scoring)
        case "per-event-proportional":
            return baselines.PerEventProportional(scoring)
        case "hypp-cumulative-watts":
            return baselines.HyPPCumulativeWatts(scoring)
        case "astraea-style":
            return baselines.AstraeaStyle()
        case "round-robin-burden":
            return baselines.RoundRobinBurden()
        case "fixed-priority":
            try:
                attributes = import_module("fairdr.workload.attributes")
            except ModuleNotFoundError as error:
                if error.name != "fairdr.workload.attributes":
                    raise
                raise NotImplementedError(
                    "Fixed-priority needs the workload owner's tenant_tiers helper"
                ) from error
            names = tuple(
                sorted((tenant.tenant for tenant in tenants), key=lambda t: t.encode("utf-8"))
            )
            tiers = tuple(attributes.tenant_tiers(root_seed, names))
            if tuple(tier.tenant for tier in tiers) != names:
                raise ValueError(
                    "Shared tenant_tiers must cover the configured tenants in UTF-8 order"
                )
            return baselines.FixedPriority(tiers)
