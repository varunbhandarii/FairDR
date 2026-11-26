"""Zero-event identity and the null event, for every implemented policy.

An empty calendar must reproduce the reference exactly with no charge, no violation and
no policy callback. An event whose cap never binds and whose plan is empty must leave
every job's attributed delay at exactly zero.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs, create_sim, observe_jobs, records, run_until
from fairdr.metrics.core import global_delay
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import DirectCharge, JobObservation, SimRecords
from fairdr.policies import baselines
from fairdr.policies.api import Action, ClusterView, CurtailmentPolicy
from fairdr.policies.fairdr import FairDR
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.attributes import event_tenant_orders
from tests.fixtures.toys import MINUTE_MS, toy1, toy2

SCORING = FairDRConfig(eta=Decimal(1))
TIERS = (baselines.TenantTier("A", 2), baselines.TenantTier("B", 0))
POLICIES: dict[str, Callable[[], CurtailmentPolicy[Any]]] = {
    "fairdr": lambda: FairDR(SCORING),
    "throughput-greedy": lambda: baselines.ThroughputGreedy(SCORING),
    "per-event-proportional": lambda: baselines.PerEventProportional(SCORING),
    "hypp-cumulative-watts": lambda: baselines.HyPPCumulativeWatts(SCORING),
    "astraea-style": baselines.AstraeaStyle,
    "fixed-priority": lambda: baselines.FixedPriority(TIERS),
    "round-robin-burden": baselines.RoundRobinBurden,
    "equal-cap": lambda: baselines.EqualCapByEntitlement(SCORING),
    "random-victim": lambda: baselines.RandomVictim(
        event_tenant_orders(0, ("A", "B"), range(1, 4))
    ),
    "themis-style": lambda: baselines.ThemisStyle(SCORING),
    "hypp-no-memory": lambda: baselines.HyPPCumulativeWatts(SCORING, "none"),
    "hypp-daily-reset": lambda: baselines.HyPPCumulativeWatts(SCORING, "day"),
    "hypp-decayed": lambda: baselines.HyPPCumulativeWatts(SCORING, "decay"),
    "horizon-planner": lambda: baselines.HorizonPlanner(SCORING, True, toy2().events),
    "horizon-planner-no-forecast": lambda: baselines.HorizonPlanner(SCORING, False),
    "least-debt-first": lambda: LeastDebtFirst(SCORING),
    "water-filling": lambda: WaterFilling(SCORING),
}


class NeverCalled:
    """A policy that fails the test if the engine ever consults it."""

    @property
    def name(self) -> str:
        return "never-called"

    def init_state(self, tenants: Sequence[TenantSpec]) -> None:
        return None

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: None
    ) -> tuple[list[Action], None]:
        raise AssertionError("on_signal called without an event")

    def on_headroom(self, view: ClusterView, state: None) -> tuple[list[Action], None]:
        raise AssertionError("on_headroom called without an event or a paused job")

    def on_charge(self, charge: DirectCharge, state: None) -> None:
        raise AssertionError("on_charge called without a curtailment")


def _run(
    inputs: EngineInputs, policy: CurtailmentPolicy[Any]
) -> tuple[SimRecords, tuple[JobObservation, ...]]:
    try:
        sim = run_until(create_sim(inputs, policy), inputs.horizon_ms)
    except NotImplementedError as error:
        pytest.skip(f"Not implemented yet (running {policy.name}): {error}")
    return records(sim), observe_jobs(sim)


@st.composite
def workloads(draw: st.DrawFn) -> EngineInputs:
    """Small two-tenant workloads on the toy power model, with no events."""
    base = toy1(events=False)
    tenants = (TenantSpec("A", 8, (0,)), TenantSpec("B", 16, (1, 2)))
    count = draw(st.integers(1, 10))
    jobs = []
    for job_id in range(1, count + 1):
        tenant = draw(st.sampled_from(tenants))
        gpus = draw(st.integers(1, tenant.quota_gpus))
        service_ms = draw(st.integers(1, 120)) * MINUTE_MS
        jobs.append(
            JobSpec(
                job_id=job_id,
                tenant=tenant.tenant,
                user="u",
                submit_ms=draw(st.integers(0, 120)) * MINUTE_MS,
                service_ms=service_ms,
                predicted_service_ms=service_ms,
                gpus=gpus,
                nodes=-(-gpus // 8),
                ckpt_interval_ms=None,
                ckpt_stall_ms=draw(st.sampled_from((0, MINUTE_MS))),
                restore_ms=draw(st.sampled_from((0, 2 * MINUTE_MS))),
                active_power_frac_permille=draw(st.integers(100, 1_000)),
                priority_tier=2 if tenant.tenant == "A" else 0,
                scheduler_estimate_ms=draw(st.sampled_from((None, service_ms))),
            )
        )
    nodes = (*base.nodes[:1], replace(base.nodes[1], node_id=1), replace(base.nodes[1], node_id=2))
    return replace(
        base,
        jobs=tuple(sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))),
        tenants=tenants,
        nodes=nodes,
        horizon_ms=2_000 * MINUTE_MS,
        dispatch=draw(st.sampled_from(("fifo", "easy"))),
    )


def _assert_zero_event_identity(inputs: EngineInputs, name: str) -> None:
    assert inputs.events == ()
    reference_log, reference = _run(inputs, NeverCalled())
    log, observed = _run(inputs, POLICIES[name]())
    assert log.transitions == reference_log.transitions
    assert observed == reference
    assert (log.charges, log.violations) == ((), ())
    assert all(not observation.pending_charges for observation in observed)


def _assert_null_event(inputs: EngineInputs, name: str) -> None:
    reference_log, reference = _run(replace(inputs, events=()), NeverCalled())
    assert reference_log.charges == ()
    log, observed = _run(inputs, POLICIES[name]())
    assert (log.charges, log.violations) == ((), ())
    assert set(global_delay(reference, observed, inputs.horizon_ms).values()) <= {0}


def _null(inputs: EngineInputs) -> EngineInputs:
    """Each toy event with a target no draw can reach, so its cap never binds."""
    return replace(inputs, events=tuple(replace(e, target_w=10**9) for e in inputs.events))


@pytest.mark.parametrize("name", POLICIES)
@pytest.mark.parametrize("toy", [toy1, toy2])
def test_empty_calendar_reproduces_the_reference_on_the_toys(
    toy: Callable[..., EngineInputs], name: str
) -> None:
    _assert_zero_event_identity(toy(events=False), name)


@pytest.mark.parametrize("name", POLICIES)
@given(inputs=workloads())
def test_empty_calendar_reproduces_the_reference(inputs: EngineInputs, name: str) -> None:
    _assert_zero_event_identity(inputs, name)


@pytest.mark.parametrize("name", POLICIES)
@pytest.mark.parametrize("toy", [toy1, toy2])
def test_null_event_attributes_no_delay_on_the_toys(
    toy: Callable[..., EngineInputs], name: str
) -> None:
    _assert_null_event(_null(toy()), name)


@pytest.mark.parametrize("name", POLICIES)
@given(
    inputs=workloads(),
    notice=st.integers(0, 200),
    lead=st.integers(0, 30),
    length=st.integers(1, 120),
)
def test_null_event_attributes_no_delay(
    inputs: EngineInputs, name: str, notice: int, lead: int, length: int
) -> None:
    start = notice + lead
    event = CurtailmentEvent(
        1, notice * MINUTE_MS, start * MINUTE_MS, (start + length) * MINUTE_MS, 10**9
    )
    _assert_null_event(replace(inputs, events=(event,)), name)
