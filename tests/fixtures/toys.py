"""The hand-solved toy instances as engine inputs, with their policy configurations.

Values follow the toy manifests exactly: whole minutes converted to integer milliseconds,
host draw 0 W, 240 W active and 30 W idle per GPU, no draining, no periodic checkpoints,
exact predictions and no resume ramp. Each tenant's jobs carry that tenant's
``baseline.tenant_tier`` value for root seed 0 (A = 2, B = 0).
"""

from dataclasses import dataclass
from decimal import Decimal

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import NodeSpec, PowerModelSpec

MINUTE_MS = 60_000
GPUS_PER_NODE = 8
TOY_POWER = PowerModelSpec(
    gpu_tdp_w=300,
    bare_idle_w=30,
    allocated_idle_w=30,
    host_w=0,
    waking_node_w=0,
    wake_ms=0,
    drain_empty_nodes=False,
)
ACTIVE_POWER_PERMILLE = 800
"""240 W of the 300 W TDP."""
TENANT_TIERS = {"A": 2, "B": 0}
"""``baseline.tenant_tier`` for root seed 0, pinned in tests/unit/test_rng.py."""


@dataclass(frozen=True, slots=True)
class ToyPolicy:
    """One policy configuration a toy lists; ``label`` names its golden folder."""

    label: str
    name: str
    config: FairDRConfig


def _job(
    job_id: int, tenant: str, gpus: int, service_min: int, *, stall_ms: int, restore_ms: int
) -> JobSpec:
    service_ms = service_min * MINUTE_MS
    return JobSpec(
        job_id=job_id,
        tenant=tenant,
        user="u",
        submit_ms=0,
        service_ms=service_ms,
        predicted_service_ms=service_ms,
        gpus=gpus,
        nodes=-(-gpus // GPUS_PER_NODE),
        ckpt_interval_ms=None,
        ckpt_stall_ms=stall_ms,
        restore_ms=restore_ms,
        active_power_frac_permille=ACTIVE_POWER_PERMILLE,
        priority_tier=TENANT_TIERS[tenant],
    )


def _event(
    event_id: int, notice_min: int, start_min: int, end_min: int, target_w: int
) -> CurtailmentEvent:
    return CurtailmentEvent(
        event_id, notice_min * MINUTE_MS, start_min * MINUTE_MS, end_min * MINUTE_MS, target_w
    )


def _nodes(tenants: tuple[TenantSpec, ...]) -> tuple[NodeSpec, ...]:
    return tuple(
        NodeSpec(node_id, tenant.tenant, GPUS_PER_NODE)
        for tenant in tenants
        for node_id in tenant.node_ids
    )


def toy1(*, events: bool = True) -> EngineInputs:
    """Toy 1: one event shedding 1,152 W of 3,840 W; J4 waits behind J3 in B's FIFO.

    ``events=False`` gives the zero-event reference with otherwise identical inputs.
    """
    stall, restore = MINUTE_MS, 2 * MINUTE_MS
    jobs = (
        _job(1, "A", 4, 120, stall_ms=stall, restore_ms=restore),
        _job(2, "A", 4, 60, stall_ms=stall, restore_ms=restore),
        _job(3, "B", 8, 180, stall_ms=stall, restore_ms=restore),
        _job(4, "B", 8, 30, stall_ms=stall, restore_ms=restore),
    )
    tenants = (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,)))
    calendar = (_event(1, 40, 50, 110, 2_688),)
    return EngineInputs(
        jobs=jobs,
        tenants=tenants,
        nodes=_nodes(tenants),
        power=TOY_POWER,
        events=calendar if events else (),
        resume_ramp_ms=0,
        horizon_ms=1_000 * MINUTE_MS,
    )


def toy2(*, events: bool = True) -> EngineInputs:
    """Toy 2: three equal events; unequal quotas test debt switching and normalization.

    ``events=False`` gives the zero-event reference with otherwise identical inputs.
    """
    jobs = (
        _job(1, "A", 16, 600, stall_ms=0, restore_ms=0),
        _job(2, "B", 8, 1_000, stall_ms=0, restore_ms=0),
    )
    tenants = (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 8, (2,)))
    calendar = (
        _event(1, 50, 60, 120, 4_080),
        _event(2, 170, 180, 240, 4_080),
        _event(3, 290, 300, 360, 4_080),
    )
    return EngineInputs(
        jobs=jobs,
        tenants=tenants,
        nodes=_nodes(tenants),
        power=TOY_POWER,
        events=calendar if events else (),
        resume_ramp_ms=0,
        horizon_ms=1_200 * MINUTE_MS,
    )


def toy3(*, events: bool = True) -> EngineInputs:
    """Toy 3: a 14-GPU gang across two nodes, a restore at ``d - s`` and a rollback.

    ``events=False`` gives the zero-event reference with otherwise identical inputs.
    """
    stall, restore = 2 * MINUTE_MS, 4 * MINUTE_MS
    jobs = (
        _job(1, "A", 14, 300, stall_ms=stall, restore_ms=restore),
        _job(2, "A", 2, 300, stall_ms=stall, restore_ms=restore),
        _job(3, "B", 8, 300, stall_ms=stall, restore_ms=restore),
    )
    tenants = (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 8, (2,)))
    calendar = (_event(1, 50, 60, 120, 2_820), _event(2, 121, 125, 185, 2_820))
    return EngineInputs(
        jobs=jobs,
        tenants=tenants,
        nodes=_nodes(tenants),
        power=TOY_POWER,
        events=calendar if events else (),
        resume_ramp_ms=0,
        horizon_ms=600 * MINUTE_MS,
    )


def _scoring(eta: str) -> FairDRConfig:
    """The toys' shared conventions: lambda 0.000001 per GPU-ms and a 10 s floor."""
    return FairDRConfig(
        eta=Decimal(eta), lambda_per_gpu_ms=Decimal("0.000001"), slowdown_floor_ms=10_000
    )


TOY1_POLICIES = (
    ToyPolicy("throughput-greedy", "throughput-greedy", _scoring("0")),
    ToyPolicy("fairdr-eta-0", "fairdr", _scoring("0")),
    ToyPolicy("fairdr-eta-4", "fairdr", _scoring("4")),
)
"""Toy 1's listed policies. FairDR's choice is the same at every eta: all debts are 0."""

TOY2_POLICIES = (
    ToyPolicy("throughput-greedy", "throughput-greedy", _scoring("0")),
    ToyPolicy("fairdr-eta-0", "fairdr", _scoring("0")),
    ToyPolicy("fairdr-eta-0.1", "fairdr", _scoring("0.1")),
    ToyPolicy("fairdr-eta-1", "fairdr", _scoring("1")),
)
"""Toy 2's listed policies: eta 0 and 0.1 keep pausing A; eta 1 switches to B at E2."""

TOY3_POLICIES = (
    ToyPolicy("throughput-greedy", "throughput-greedy", _scoring("0")),
    ToyPolicy("fairdr-eta-1", "fairdr", _scoring("1")),
)
"""Toy 3's listed policies. Every compliant plan contains J1, so all select it at both events."""

TOYS = {
    "toy1": (toy1, TOY1_POLICIES),
    "toy2": (toy2, TOY2_POLICIES),
    "toy3": (toy3, TOY3_POLICIES),
}
