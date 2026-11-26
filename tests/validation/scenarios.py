"""Random curtailment scenarios, the policy roster and record-derived step functions.

Shared by the exact validation tests. Instances are small multi-tenant clusters of
eight-GPU nodes on the parameter-sheet power model, with one or two events whose targets
lie between the idle floor and full draw, so caps sometimes bind, sometimes not, and are
sometimes infeasible. Every quantity is an integer.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Any

from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import (
    DirectCharge,
    JobState,
    NodeSpec,
    PowerModelSpec,
    SimRecords,
    TransitionKind,
)
from fairdr.policies import baselines
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.fairdr import FairDR
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.attributes import event_tenant_orders, tenant_tiers

MINUTE = 60_000
HOUR = 60 * MINUTE
GPUS_PER_NODE = 8

POWER = PowerModelSpec(
    gpu_tdp_w=300,
    bare_idle_w=30,
    allocated_idle_w=60,
    host_w=560,
    waking_node_w=800,
    wake_ms=5 * MINUTE,
    drain_empty_nodes=False,
)
"""Parameter-sheet draws; draining is switched on per test where it is allowed."""

SCORING = FairDRConfig(eta=Decimal(1))
SCORING_ETA_0 = FairDRConfig(eta=Decimal(0))

PolicyFactory = Callable[[EngineInputs, FairDRConfig, int], CurtailmentPolicy[Any]]
"""Builds a policy from the scenario, the scoring parameters and a time scale ``k``: the
policies' own time constants (HyPP's decay half-life, the planner's look-ahead) are
multiplied by ``k`` so the time-scaling test can scale them with every other time."""

ROOT_SEED = 0
"""Seed of the seeded construction parameters: fixed-priority tiers and per-event orders."""


def _names(inputs: EngineInputs) -> tuple[str, ...]:
    return tuple(tenant.tenant for tenant in inputs.tenants)


def _orders(inputs: EngineInputs) -> tuple[baselines.EventOrder, ...]:
    """Each event's seeded tenant order, as ``build_policy`` draws it."""
    return event_tenant_orders(
        ROOT_SEED, _names(inputs), (event.event_id for event in inputs.events)
    )


POLICIES: dict[str, PolicyFactory] = {
    "fairdr": lambda inputs, scoring, k: FairDR(scoring),
    "throughput-greedy": lambda inputs, scoring, k: baselines.ThroughputGreedy(scoring),
    "per-event-proportional": lambda inputs, scoring, k: baselines.PerEventProportional(
        scoring, _orders(inputs)
    ),
    "hypp-cumulative-watts": lambda inputs, scoring, k: baselines.HyPPCumulativeWatts(scoring),
    "astraea-style": lambda inputs, scoring, k: baselines.AstraeaStyle(),
    "fixed-priority": lambda inputs, scoring, k: baselines.FixedPriority(
        tenant_tiers(ROOT_SEED, _names(inputs))
    ),
    "round-robin-burden": lambda inputs, scoring, k: baselines.RoundRobinBurden(),
    "equal-cap": lambda inputs, scoring, k: baselines.EqualCapByEntitlement(
        scoring, _orders(inputs)
    ),
    "random-victim": lambda inputs, scoring, k: baselines.RandomVictim(_orders(inputs)),
    "themis-style": lambda inputs, scoring, k: baselines.ThemisStyle(scoring),
    "hypp-no-memory": lambda inputs, scoring, k: baselines.HyPPCumulativeWatts(scoring, "none"),
    "hypp-daily-reset": lambda inputs, scoring, k: baselines.HyPPCumulativeWatts(scoring, "day"),
    "hypp-decayed": lambda inputs, scoring, k: baselines.HyPPCumulativeWatts(
        scoring, "decay", baselines.HYPP_DECAY_HALF_LIFE_MS * k
    ),
    "horizon-planner": lambda inputs, scoring, k: baselines.HorizonPlanner(
        scoring, True, inputs.events, baselines.DAY_MS * k
    ),
    "horizon-planner-no-forecast": lambda inputs, scoring, k: baselines.HorizonPlanner(
        scoring, False, (), baselines.DAY_MS * k
    ),
    "least-debt-first": lambda inputs, scoring, k: LeastDebtFirst(scoring),
    "water-filling": lambda inputs, scoring, k: WaterFilling(scoring),
}
"""Every policy ``build_policy`` constructs except the opt-in admission-aware FairDR, built
from the scenario as ``build_policy`` builds it: seeded parameters from ``ROOT_SEED``, the
horizon planner's calendar from the scenario's events."""


DISPATCHES = ("fifo", "easy", "easy-reserved")
"""FIFO; EASY whose deferred head stops its tenant's backfill (``deferred_backfill:
blocked``); and EASY that backfills around a deferred head (``reserved``), the experiments'
setting."""


def policy(name: str, inputs: EngineInputs, scoring: FairDRConfig = SCORING, k: int = 1) -> Any:
    return POLICIES[name](inputs, scoring, k)


def idle_floor_w(inputs: EngineInputs) -> int:
    """Draw of the cluster with every node on and every GPU idle."""
    power = inputs.power
    return sum(power.host_w + node.gpu_count * power.bare_idle_w for node in inputs.nodes)


def full_draw_w(inputs: EngineInputs) -> int:
    power = inputs.power
    return sum(power.host_w + node.gpu_count * power.gpu_tdp_w for node in inputs.nodes)


@dataclass(frozen=True, slots=True)
class Shape:
    """Instance options. ``tenant_gpu_cap`` bounds each tenant's total job GPUs (a value
    of at most one node's GPUs makes the cluster uncongested); ``periodic`` enables
    periodic checkpoints; ``events`` is the inclusive range of event counts; ``dispatch``
    is the engine's dispatcher. Jobs carry scheduler estimates from 1 minute to 5 hours,
    often below their service so they overrun, and with ``limit_estimates`` sometimes
    none (the 14-day limit). ``deferred_queue`` adds, when the tenant's GPU cap allows, a
    full-node job arriving during the first event with one to three short one-GPU jobs
    queued behind it: the cap tends to defer the wide head and admit the narrow followers,
    which is where EASY ``reserved`` (backfill around a deferred head) departs from
    ``blocked``."""

    tenants: tuple[tuple[str, int], ...] = (("A", 2), ("B", 1), ("C", 1))
    max_jobs: int = 10
    max_gpus: int = 8
    tenant_gpu_cap: int | None = None
    periodic: bool = False
    drain: bool = False
    events: tuple[int, int] = (1, 2)
    permille_step: int = 1
    dispatch: str = "fifo"
    limit_estimates: bool = True
    deferred_queue: bool = True


@st.composite
def instances(draw: st.DrawFn, shape: Shape | None = None) -> EngineInputs:
    """A random workload and calendar on ``shape``'s cluster."""
    shape = Shape() if shape is None else shape
    tenants: list[TenantSpec] = []
    nodes: list[NodeSpec] = []
    next_node = 0
    for name, count in shape.tenants:
        ids = tuple(range(next_node, next_node + count))
        next_node += count
        tenants.append(TenantSpec(name, GPUS_PER_NODE * count, ids))
        nodes.extend(NodeSpec(node_id, name, GPUS_PER_NODE) for node_id in ids)
    used = dict.fromkeys((name for name, _ in shape.tenants), 0)
    jobs: list[JobSpec] = []
    for job_id in range(1, draw(st.integers(1, shape.max_jobs)) + 1):
        tenant = draw(st.sampled_from(tenants))
        limit = min(shape.max_gpus, tenant.quota_gpus)
        if shape.tenant_gpu_cap is not None:
            limit = min(limit, shape.tenant_gpu_cap - used[tenant.tenant])
            if limit < 1:
                continue
        gpus = draw(st.integers(1, limit))
        used[tenant.tenant] += gpus
        service = draw(st.integers(1, 240)) * MINUTE + draw(st.integers(0, 59)) * 1_000
        interval = draw(st.sampled_from((20, 30, 45))) * MINUTE if shape.periodic else None
        permille = draw(st.integers(70, 100)) * 10 if shape.permille_step == 10 else None
        estimate = draw(st.integers(1, 300)) * MINUTE + draw(st.integers(0, 59_999))
        if shape.limit_estimates and draw(st.integers(0, 3)) == 0:
            estimate = None
        jobs.append(
            JobSpec(
                job_id=job_id,
                tenant=tenant.tenant,
                user=f"u{job_id % 3}",
                submit_ms=draw(st.integers(0, 180)) * MINUTE,
                service_ms=service,
                predicted_service_ms=max(1, service + draw(st.integers(-30, 30)) * MINUTE),
                gpus=gpus,
                nodes=-(-gpus // GPUS_PER_NODE),
                ckpt_interval_ms=interval,
                ckpt_stall_ms=draw(st.sampled_from((0, 3_600, 2 * MINUTE))),
                restore_ms=draw(st.sampled_from((0, 40_000, 60_000))),
                active_power_frac_permille=permille or draw(st.integers(700, 870)),
                priority_tier=0,
                scheduler_estimate_ms=estimate,
            )
        )
    if not jobs:
        jobs.append(JobSpec(1, tenants[0].tenant, "u0", 0, HOUR, HOUR, 1, 1, None, 0, 0, 800, 0))
    inputs = EngineInputs(
        tuple(sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))),
        tuple(tenants),
        tuple(nodes),
        replace(POWER, drain_empty_nodes=shape.drain),
        (),
        0,
        20 * HOUR,
        "easy" if shape.dispatch == "easy" else "fifo",
    )
    floor, full = idle_floor_w(inputs), full_draw_w(inputs)
    events: list[CurtailmentEvent] = []
    time = draw(st.integers(10, 150))
    for event_id in range(1, draw(st.integers(*shape.events)) + 1):
        notice = time * MINUTE
        start = notice + draw(st.sampled_from((0, 1, 10, 30))) * MINUTE
        end = start + draw(st.integers(10, 240)) * MINUTE
        target = draw(st.integers(floor - floor // 10, full))
        events.append(CurtailmentEvent(event_id, notice, start, end, target))
        time = end // MINUTE + draw(st.integers(0, 120))
    if shape.deferred_queue and draw(st.booleans()):
        first_id = max(job.job_id for job in jobs) + 1
        jobs.extend(_deferred_queue(draw, shape, tenants, used, events[0], first_id))
        jobs.sort(key=lambda job: (job.submit_ms, job.job_id))
    return replace(inputs, jobs=tuple(jobs), events=tuple(events))


def _deferred_queue(
    draw: st.DrawFn,
    shape: Shape,
    tenants: Sequence[TenantSpec],
    used: dict[str, int],
    event: CurtailmentEvent,
    first_id: int,
) -> list[JobSpec]:
    """A full-node head arriving during ``event`` and short one-GPU jobs queued behind it."""
    tenant = draw(st.sampled_from(tenants))
    count = draw(st.integers(1, 3))
    if shape.tenant_gpu_cap is not None and used[tenant.tenant] + GPUS_PER_NODE + count > (
        shape.tenant_gpu_cap
    ):
        return []
    used[tenant.tenant] += GPUS_PER_NODE + count
    arrival = event.start_ms + draw(st.integers(0, (event.end_ms - event.start_ms) // 2))
    interval = draw(st.sampled_from((20, 30, 45))) * MINUTE if shape.periodic else None
    jobs = []
    for index in range(count + 1):
        head = index == 0
        service = draw(st.integers(30, 120) if head else st.integers(2, 30)) * MINUTE
        jobs.append(
            JobSpec(
                job_id=first_id + index,
                tenant=tenant.tenant,
                user=f"u{index % 3}",
                submit_ms=arrival + index * 1_000,
                service_ms=service,
                predicted_service_ms=service,
                gpus=GPUS_PER_NODE if head else 1,
                nodes=1,
                ckpt_interval_ms=interval,
                ckpt_stall_ms=draw(st.sampled_from((0, 3_600))),
                restore_ms=draw(st.sampled_from((0, 40_000))),
                active_power_frac_permille=draw(st.integers(70, 87)) * 10,
                priority_tier=0,
                scheduler_estimate_ms=service + draw(st.integers(0, 5)) * MINUTE,
            )
        )
    return jobs


# ---------------------------------------------------------------------------- step functions


WAITING = frozenset(
    (
        JobState.QUEUED,
        JobState.DEFERRED,
        JobState.PAUSED,
        JobState.CHECKPOINTING,
        JobState.RESTORING,
    )
)
"""Arrived, unfinished and making no progress: the states in which ``C_j`` grows."""

ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))


def state_spans(records: SimRecords, end_ms: int) -> dict[int, list[tuple[int, int, JobState]]]:
    """Per job, the half-open spans ``[start, end)`` in each state, up to ``end_ms``.

    Built from the job-state transitions in record order; a job's state before its first
    transition is NOT_ARRIVED. Zero-length spans from same-instant changes are dropped.
    """
    current: dict[int, tuple[int, JobState]] = {}
    spans: dict[int, list[tuple[int, int, JobState]]] = {}
    for record in records.transitions:
        if record.kind is not TransitionKind.JOB_STATE or record.job_id is None:
            continue
        assert record.state_after is not None
        since, state = current.get(record.job_id, (record.time_ms, JobState.NOT_ARRIVED))
        if record.time_ms > since:
            spans.setdefault(record.job_id, []).append((since, record.time_ms, state))
        current[record.job_id] = (record.time_ms, record.state_after)
    for job_id, (since, state) in current.items():
        if end_ms > since:
            spans.setdefault(job_id, []).append((since, end_ms, state))
    return spans


def time_in(
    spans: Iterable[tuple[int, int, JobState]],
    states: frozenset[JobState],
    start_ms: int,
    end_ms: int,
) -> int:
    """Total time inside ``[start_ms, end_ms)`` spent in any of ``states``."""
    return sum(
        max(0, min(high, end_ms) - max(low, start_ms))
        for low, high, state in spans
        if state in states
    )


def rollback_ms(charges: Iterable[DirectCharge], start_ms: int, end_ms: int) -> dict[int, int]:
    """Per job, the service lost to rollbacks whose loss time lies in ``[start_ms, end_ms)``."""
    lost: dict[int, int] = {}
    for charge in charges:
        if charge.kind == "rollback" and start_ms <= charge.interval_start_ms < end_ms:
            lost[charge.job_id] = lost.get(charge.job_id, 0) + charge.duration_ms
    return lost


def run(inputs: EngineInputs, name: str, t_ms: int | None = None, **kwargs: Any) -> engine.Sim:
    """A fresh run of the named policy, advanced to ``t_ms`` (the horizon by default)."""
    sim = engine.create_sim(inputs, policy(name, inputs, **kwargs))
    return engine.run_until(sim, inputs.horizon_ms if t_ms is None else t_ms)


def with_dispatch(inputs: EngineInputs, dispatch: str) -> EngineInputs:
    """The same instance under the named dispatcher and deferred-head rule."""
    if dispatch not in DISPATCHES:
        raise ValueError(f"Unknown dispatch {dispatch!r}")
    return replace(
        inputs,
        dispatch="fifo" if dispatch == "fifo" else "easy",
        deferred_backfill="reserved" if dispatch == "easy-reserved" else "blocked",
    )
