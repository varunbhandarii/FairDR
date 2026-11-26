"""Stateful exploration of the engine under every baseline.

Each example draws a small instance and a baseline, then interleaves advancing the clock
with snapshot, restore and fork checks. After every step the engine invariants hold, no
tenant holds more than its quota, power stays at or below an active cap unless a
violation is open, and a twin run has produced exactly the same records: FairDR at
eta = 0 for throughput-greedy, and a separately constructed instance of the same policy
for every other baseline.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

from fairdr.config import FairDRConfig
from fairdr.core.engine import (
    EngineInputs,
    Sim,
    _cause,
    _fits_power,
    _placement,
    _power,
    _projected_admission,
    _view,
    create_sim,
    digest,
    fork,
    observe_jobs,
    records,
    restore,
    run_until,
    snapshot,
)
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import DirectCharge, JobState, NodeSpec, PowerModelSpec
from fairdr.policies import baselines
from fairdr.policies.admission import AdmissionAwareFairDR
from fairdr.policies.api import Action, ClusterView, CurtailmentPolicy
from fairdr.policies.common import projected_admission_w
from fairdr.policies.fairdr import FairDR
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.attributes import event_tenant_orders
from tests.fixtures.engine_cases import assert_reservations_match
from tests.fixtures.views import ALLOCATED, GPUS_PER_NODE, TENANT_NAMES, check_view, tenants

MINUTE = 60_000
HORIZON_MS = 3_000 * MINUTE
CONFIG = FairDRConfig(eta=Decimal(0))


def _orders(inputs: EngineInputs) -> tuple[baselines.EventOrder, ...]:
    """Seeded per-event tenant orders for the calendar, as the experiment runner builds them."""
    return event_tenant_orders(
        0, (spec.tenant for spec in inputs.tenants), (event.event_id for event in inputs.events)
    )


def _tiers(inputs: EngineInputs) -> baselines.FixedPriority:
    """Tiers 0, 1, 2, 0, ... over the tenants in UTF-8 order."""
    names = sorted((spec.tenant for spec in inputs.tenants), key=lambda name: name.encode())
    return baselines.FixedPriority(
        tuple(baselines.TenantTier(name, index % 3) for index, name in enumerate(names))
    )


BASELINES: dict[str, Callable[[EngineInputs], CurtailmentPolicy[Any]]] = {
    "throughput-greedy": lambda inputs: baselines.ThroughputGreedy(CONFIG),
    "per-event-proportional": lambda inputs: baselines.PerEventProportional(
        CONFIG, _orders(inputs)
    ),
    "hypp-cumulative-watts": lambda inputs: baselines.HyPPCumulativeWatts(CONFIG),
    "astraea-style": lambda inputs: baselines.AstraeaStyle(),
    "round-robin-burden": lambda inputs: baselines.RoundRobinBurden(),
    "fixed-priority": _tiers,
    "fairdr-admission-aware": lambda inputs: AdmissionAwareFairDR(FairDRConfig(eta=Decimal(1))),
    "equal-cap": lambda inputs: baselines.EqualCapByEntitlement(CONFIG, _orders(inputs)),
    "random-victim": lambda inputs: baselines.RandomVictim(_orders(inputs)),
    "themis-style": lambda inputs: baselines.ThemisStyle(CONFIG),
    "hypp-no-memory": lambda inputs: baselines.HyPPCumulativeWatts(CONFIG, "none", 360 * MINUTE),
    "hypp-daily-reset": lambda inputs: baselines.HyPPCumulativeWatts(CONFIG, "day", 360 * MINUTE),
    "hypp-decayed": lambda inputs: baselines.HyPPCumulativeWatts(CONFIG, "decay", 360 * MINUTE),
    "horizon-planner": lambda inputs: baselines.HorizonPlanner(CONFIG, True, inputs.events),
    "horizon-planner-no-forecast": lambda inputs: baselines.HorizonPlanner(CONFIG, False),
    "least-debt-first": lambda inputs: LeastDebtFirst(CONFIG),
    "water-filling": lambda inputs: WaterFilling(CONFIG),
}


@dataclass(frozen=True, slots=True)
class ViewChecked[State]:
    """Delegates to a policy after checking that every view it is given is consistent."""

    policy: CurtailmentPolicy[State]

    @property
    def name(self) -> str:
        return self.policy.name

    def init_state(self, tenants: Sequence[TenantSpec]) -> State:
        return self.policy.init_state(tenants)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: State
    ) -> tuple[list[Action], State]:
        check_view(view)
        assert view.active_event == event
        return self.policy.on_signal(view, event, state)

    def on_headroom(self, view: ClusterView, state: State) -> tuple[list[Action], State]:
        check_view(view)
        return self.policy.on_headroom(view, state)

    def on_charge(self, charge: DirectCharge, state: State) -> State:
        return self.policy.on_charge(charge, state)


@st.composite
def engine_instances(draw: st.DrawFn) -> EngineInputs:
    """2 or 3 tenants of 1 or 2 nodes, 1 to 12 jobs and up to 2 events. Times are mostly
    whole minutes, so arrivals, completions and event boundaries often coincide."""
    names = draw(st.lists(st.sampled_from(TENANT_NAMES), min_size=2, max_size=3, unique=True))
    specs = tenants(*((name, draw(st.integers(1, 2))) for name in names))
    nodes = tuple(
        NodeSpec(node, spec.tenant, GPUS_PER_NODE) for spec in specs for node in spec.node_ids
    )
    bare = draw(st.integers(0, 60))
    power = PowerModelSpec(
        gpu_tdp_w=300,
        bare_idle_w=bare,
        allocated_idle_w=draw(st.integers(bare, 120)),
        host_w=draw(st.sampled_from((0, 560))),
        waking_node_w=0,
        wake_ms=0,
        drain_empty_nodes=False,
    )

    def minutes(low: int, high: int) -> int:
        jitter = draw(st.sampled_from((0, 0, 0, 1, 30_000)))
        return draw(st.integers(low, high)) * MINUTE + jitter

    jobs = []
    for job_id in sorted(draw(st.lists(st.integers(0, 99), min_size=1, max_size=12, unique=True))):
        spec = draw(st.sampled_from(specs))
        service = minutes(1, 240)
        exact = draw(st.booleans())
        jobs.append(
            JobSpec(
                job_id=job_id,
                tenant=spec.tenant,
                user="u",
                submit_ms=minutes(0, 120),
                service_ms=service,
                predicted_service_ms=service if exact else minutes(1, 480),
                gpus=draw(st.sampled_from(sorted({1, 2, 4, 8, spec.quota_gpus}))),
                nodes=1,
                ckpt_interval_ms=None,
                ckpt_stall_ms=draw(st.integers(0, 3)) * MINUTE,
                restore_ms=draw(st.integers(0, 3)) * MINUTE,
                active_power_frac_permille=draw(st.integers(0, 1000)),
                priority_tier=0,
                scheduler_estimate_ms=draw(st.sampled_from((None, service, minutes(1, 480)))),
            )
        )
    peak_w = sum(power.host_w + GPUS_PER_NODE * power.gpu_tdp_w for _ in nodes)
    events = []
    cursor = 0
    for event_id in range(draw(st.integers(0, 2))):
        notice = cursor + minutes(0, 200)
        # Short leads force rollback when notice is shorter than the stall; long ones let
        # completions during notice make plans unnecessary.
        start = notice + draw(st.sampled_from((0, 1, 2, 3, 10, 30, 60))) * MINUTE
        end = start + draw(st.integers(1, 120)) * MINUTE
        events.append(CurtailmentEvent(event_id, notice, start, end, draw(st.integers(0, peak_w))))
        cursor = end
    dispatch = draw(st.sampled_from(("fifo", "easy")))
    deferred = draw(st.sampled_from(("blocked", "reserved"))) if dispatch == "easy" else "blocked"
    return EngineInputs(
        tuple(jobs), specs, nodes, power, tuple(events), 0, HORIZON_MS, dispatch, deferred
    )


def _trajectory(sim: Sim) -> tuple[object, ...]:
    log = records(sim)
    return (sim.now_ms, log.transitions, log.charges, log.violations, observe_jobs(sim))


class EngineMachine(RuleBasedStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: EngineInputs | None = None
        self.sim: Sim | None = None
        self.twin: Sim | None = None
        self.last_now = 0

    @initialize(inputs=engine_instances(), name=st.sampled_from(sorted(BASELINES)))
    def build(self, inputs: EngineInputs, name: str) -> None:
        self.inputs = inputs
        self.sim = create_sim(inputs, ViewChecked(BASELINES[name](inputs)))
        if name == "throughput-greedy":
            self.twin = create_sim(inputs, ViewChecked(FairDR(CONFIG)))
        else:
            self.twin = create_sim(inputs, ViewChecked(BASELINES[name](inputs)))

    def _later(self, minutes: int, extra_ms: int) -> int:
        assert self.inputs is not None and self.sim is not None
        return min(self.inputs.horizon_ms, self.sim.now_ms + minutes * MINUTE + extra_ms)

    def _advance_twin(self) -> None:
        assert self.sim is not None and self.twin is not None
        run_until(self.twin, self.sim.now_ms)

    @rule(minutes=st.integers(0, 240), extra_ms=st.sampled_from((0, 1, 30_000)))
    def advance(self, minutes: int, extra_ms: int) -> None:
        assert self.sim is not None
        run_until(self.sim, self._later(minutes, extra_ms))
        self._advance_twin()

    @rule(minutes=st.integers(0, 240))
    def snapshot_and_restore_agree(self, minutes: int) -> None:
        assert self.sim is not None
        before = digest(self.sim)
        snap = snapshot(self.sim)
        assert digest(self.sim) == before
        restored, spare = restore(snap), restore(snap)
        assert digest(restored) == digest(spare) == before
        later = self._later(minutes, 0)
        run_until(restored, later)
        run_until(self.sim, later)
        assert digest(restored) == digest(self.sim)
        assert _trajectory(restored) == _trajectory(self.sim)
        # Advancing one restored copy leaves the snapshot and the other copy untouched.
        assert digest(spare) == before == digest(restore(snap))
        self.sim = restored
        self._advance_twin()

    @rule(first=st.integers(0, 120), second=st.integers(0, 120))
    def split_runs_and_observation_are_neutral(self, first: int, second: int) -> None:
        assert self.sim is not None
        snap = snapshot(self.sim)
        direct, split = restore(snap), restore(snap)
        middle = self._later(first, 0)
        end = min(self.sim.inputs.horizon_ms, middle + second * MINUTE)
        run_until(direct, end)
        run_until(split, middle)
        observe_jobs(split)
        records(split, after_record_id=0)
        digest(split)
        run_until(split, end)
        assert digest(direct) == digest(split)
        self.sim = split
        self._advance_twin()

    @rule()
    def fork_without_a_drop_continues_the_run(self) -> None:
        assert self.sim is not None
        forked = fork(snapshot(self.sim))
        assert digest(forked) == digest(self.sim)
        later = self._later(60, 0)
        run_until(forked, later)
        run_until(self.sim, later)
        assert digest(forked) == digest(self.sim)
        self._advance_twin()

    @invariant()
    def engine_invariants_hold(self) -> None:
        if self.sim is None:
            return
        check(self.sim)
        assert self.sim.now_ms >= self.last_now
        self.last_now = self.sim.now_ms

    @invariant()
    def tenants_stay_within_quota(self) -> None:
        if self.sim is None:
            return
        held = dict.fromkeys((spec.tenant for spec in self.sim.inputs.tenants), 0)
        for job in observe_jobs(self.sim):
            if job.state in ALLOCATED:
                held[job.tenant] += job.gpus
        assert all(held[spec.tenant] <= spec.quota_gpus for spec in self.sim.inputs.tenants)

    @invariant()
    def active_cap_holds_unless_a_violation_is_open(self) -> None:
        if self.sim is None or self.sim._active is None:
            return
        target = self.sim._events[self.sim._active].target_w
        # The audit has run for every processed instant; an excess must be on an open interval.
        assert _power(self.sim) <= target or self.sim._violation is not None

    @invariant()
    def incremental_admission_guard_matches_the_shared_preview(self) -> None:
        if self.sim is None or (event_id := _cause(self.sim)) is None:
            return
        deadline = (
            self.sim.now_ms if self.sim._active is not None else self.sim._events[event_id].start_ms
        )
        view = _view(self.sim)
        target = self.sim._events[event_id].target_w
        for index, job in enumerate(self.sim._jobs):
            if observe_jobs(self.sim)[index].state not in (JobState.QUEUED, JobState.DEFERRED):
                continue
            placement = _placement(self.sim, index)
            if placement is None:
                continue
            shared = projected_admission_w(view, job.job_id, placement, deadline_ms=deadline)
            assert _projected_admission(self.sim, index, placement, deadline) == shared
            assert _fits_power(self.sim, index, placement) is (shared <= target)

    @invariant()
    def the_engine_reservation_matches_the_view_reservation(self) -> None:
        if self.sim is None or self.sim.inputs.dispatch != "easy":
            return
        assert_reservations_match(self.sim)

    @invariant()
    def the_twin_follows_the_same_trajectory(self) -> None:
        if self.sim is None or self.twin is None:
            return
        assert _trajectory(self.twin) == _trajectory(self.sim)


EngineMachine.TestCase.settings = settings(
    EngineMachine.TestCase.settings, stateful_step_count=20, deadline=None
)
TestEngineMachine = EngineMachine.TestCase
