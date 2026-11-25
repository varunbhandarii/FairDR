"""Small random instances for the offline references, and the seven policies to compare.

Instances use the toy power model on two tenants (A: one 8-GPU node, B: two), two to six
jobs and one or two disjoint events, so the exact search stays within a few hundred leaves.
"""

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from typing import Any

from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import (
    AstraeaStyle,
    FixedPriority,
    HyPPCumulativeWatts,
    PerEventProportional,
    RoundRobinBurden,
    TenantTier,
    ThroughputGreedy,
)
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import MINUTE_MS, TENANT_TIERS, toy1

SCORING = FairDRConfig(eta=Decimal(1))
POLICIES: dict[str, Callable[[], CurtailmentPolicy[Any]]] = {
    "fairdr": lambda: FairDR(SCORING),
    "throughput-greedy": lambda: ThroughputGreedy(SCORING),
    "per-event-proportional": lambda: PerEventProportional(SCORING),
    "hypp-cumulative-watts": lambda: HyPPCumulativeWatts(SCORING),
    "astraea-style": AstraeaStyle,
    "round-robin-burden": RoundRobinBurden,
    "fixed-priority": lambda: FixedPriority(
        tuple(TenantTier(name, tier) for name, tier in sorted(TENANT_TIERS.items()))
    ),
}
"""Every policy on ``main``, configured as in the toy notes (root seed 0 tiers)."""


@st.composite
def small_instances(draw: st.DrawFn) -> EngineInputs:
    """Two to six jobs on 24 GPUs with one or two events whose caps often bind."""
    base = toy1(events=False)
    tenants = (TenantSpec("A", 8, (0,)), TenantSpec("B", 16, (1, 2)))
    jobs: list[JobSpec] = []
    for job_id in range(1, draw(st.integers(2, 6)) + 1):
        tenant = draw(st.sampled_from(tenants))
        gpus = draw(st.sampled_from((2, 4, 8) if tenant.tenant == "A" else (2, 4, 8, 16)))
        service_ms = draw(st.integers(10, 240)) * MINUTE_MS
        jobs.append(
            JobSpec(
                job_id=job_id,
                tenant=tenant.tenant,
                user="u",
                submit_ms=draw(st.integers(0, 60)) * MINUTE_MS,
                service_ms=service_ms,
                predicted_service_ms=service_ms,
                gpus=gpus,
                nodes=-(-gpus // 8),
                ckpt_interval_ms=None,
                ckpt_stall_ms=draw(st.sampled_from((0, MINUTE_MS))),
                restore_ms=draw(st.sampled_from((0, 2 * MINUTE_MS))),
                active_power_frac_permille=draw(st.integers(500, 1_000)),
                priority_tier=TENANT_TIERS[tenant.tenant],
            )
        )
    events: list[CurtailmentEvent] = []
    time = draw(st.integers(10, 60))
    for event_id in range(1, draw(st.integers(1, 2)) + 1):
        start = time + draw(st.integers(0, 15))
        end = start + draw(st.integers(10, 90))
        target = draw(st.integers(720, 7_200))
        events.append(
            CurtailmentEvent(event_id, time * MINUTE_MS, start * MINUTE_MS, end * MINUTE_MS, target)
        )
        time = end + draw(st.integers(0, 120))
    nodes = (*base.nodes[:1], replace(base.nodes[1], node_id=1), replace(base.nodes[1], node_id=2))
    return replace(
        base,
        jobs=tuple(sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))),
        tenants=tenants,
        nodes=nodes,
        events=tuple(events),
        horizon_ms=2_000 * MINUTE_MS,
    )
