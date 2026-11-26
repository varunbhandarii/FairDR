"""Engine-level micro-scenarios for the baselines, checked against their source papers.

Conventions shared by every scenario: host draw 0 W, 240 W active and 30 W idle per GPU,
no draining, 8 GPUs per node, zero checkpoint stall and restore, exact predictions and no
resume ramp. Pausing a g-GPU job therefore frees exactly 210 * g W, and a full node draws
1,920 W. Times are whole minutes; a notice comes 10 minutes before its event starts.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from fairdr.core.engine import EngineInputs, Sim, create_sim, records, run_until
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import DirectCharge, NodeSpec, PowerModelSpec
from fairdr.policies.api import Action, ClusterView, CurtailmentPolicy, Pause

MINUTE = 60_000
GPUS_PER_NODE = 8
POWER = PowerModelSpec(
    gpu_tdp_w=300,
    bare_idle_w=30,
    allocated_idle_w=30,
    host_w=0,
    waking_node_w=0,
    wake_ms=0,
    drain_empty_nodes=False,
)


def job(job_id: int, tenant: str, gpus: int, service_min: int, submit_min: int = 0) -> JobSpec:
    """A job with exact predictions, no checkpoint stall and no restore."""
    service = service_min * MINUTE
    return JobSpec(
        job_id=job_id,
        tenant=tenant,
        user="u",
        submit_ms=submit_min * MINUTE,
        service_ms=service,
        predicted_service_ms=service,
        gpus=gpus,
        nodes=-(-gpus // GPUS_PER_NODE),
        ckpt_interval_ms=None,
        ckpt_stall_ms=0,
        restore_ms=0,
        active_power_frac_permille=800,
        priority_tier=0,
    )


def event(event_id: int, start_min: int, end_min: int, target_w: int) -> CurtailmentEvent:
    """An event announced 10 minutes before it starts."""
    return CurtailmentEvent(
        event_id, (start_min - 10) * MINUTE, start_min * MINUTE, end_min * MINUTE, target_w
    )


def instance(
    tenants: Sequence[TenantSpec],
    jobs: Sequence[JobSpec],
    events: Sequence[CurtailmentEvent],
    horizon_min: int,
) -> EngineInputs:
    ordered = tuple(sorted(tenants, key=lambda spec: spec.tenant.encode("utf-8")))
    return EngineInputs(
        jobs=tuple(sorted(jobs, key=lambda spec: (spec.submit_ms, spec.job_id))),
        tenants=ordered,
        nodes=tuple(
            NodeSpec(node_id, spec.tenant, GPUS_PER_NODE)
            for spec in ordered
            for node_id in spec.node_ids
        ),
        power=POWER,
        events=tuple(sorted(events, key=lambda spec: (spec.notice_ms, spec.event_id))),
        resume_ramp_ms=0,
        horizon_ms=horizon_min * MINUTE,
    )


@dataclass(slots=True)
class Recording[State]:
    """Delegates to a policy and records the Pause actions it returns, per event, in order."""

    policy: CurtailmentPolicy[State]
    picks: dict[int, list[int]] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.policy.name

    def init_state(self, tenants: Sequence[TenantSpec]) -> State:
        return self.policy.init_state(tenants)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: State
    ) -> tuple[list[Action], State]:
        actions, state = self.policy.on_signal(view, event, state)
        self._record(event.event_id, actions)
        return actions, state

    def on_headroom(self, view: ClusterView, state: State) -> tuple[list[Action], State]:
        actions, state = self.policy.on_headroom(view, state)
        if view.active_event is not None:
            self._record(view.active_event.event_id, actions)
        return actions, state

    def on_charge(self, charge: DirectCharge, state: State) -> State:
        return self.policy.on_charge(charge, state)

    def _record(self, event_id: int, actions: Sequence[Action]) -> None:
        pauses = [action.job_id for action in actions if isinstance(action, Pause)]
        if pauses:
            self.picks.setdefault(event_id, []).extend(pauses)


@dataclass(frozen=True, slots=True)
class Outcome:
    """A finished run: the Pause actions per event in selection order, the jobs each event
    actually paused, and the policy's final state."""

    picks: dict[int, list[int]]
    paused: dict[int, list[int]]
    state: Any
    sim: Sim


def run(inputs: EngineInputs, policy: CurtailmentPolicy[Any]) -> Outcome:
    recording = Recording(policy)
    sim = run_until(create_sim(inputs, recording), inputs.horizon_ms)
    paused: dict[int, set[int]] = {spec.event_id: set() for spec in inputs.events}
    for charge in records(sim).charges:
        if charge.kind == "pause":
            paused[charge.cause_event_id].add(charge.job_id)
    return Outcome(
        dict(recording.picks),
        {event_id: sorted(jobs) for event_id, jobs in paused.items()},
        sim.policy_state,
        sim,
    )


def victims(outcome: Outcome) -> list[list[int]]:
    """The jobs each event paused, in event order."""
    return [outcome.paused[event_id] for event_id in sorted(outcome.paused)]


TWO_NODES = (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,)))
"""Two tenants with one node and an 8-GPU quota each."""


def h1() -> EngineInputs:
    """HyPP H1: one 120-minute event, then five 30-minute events; each needs one gang."""
    windows = ((60, 180), (300, 330), (400, 430), (500, 530), (600, 630), (700, 730))
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 3_000), job(2, "B", 8, 2_000)),
        tuple(event(n, start, end, 2_160) for n, (start, end) in enumerate(windows, 1)),
        800,
    )


def h2() -> EngineInputs:
    """HyPP H2: A holds twice B's quota; six 60-minute events, each needing one gang."""
    return instance(
        (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 8, (2,))),
        (job(1, "A", 8, 5_000), job(2, "B", 8, 4_500), job(3, "A", 8, 4_000)),
        tuple(event(k + 1, 60 + 120 * k, 120 + 120 * k, 4_080) for k in range(6)),
        800,
    )


def h3() -> EngineInputs:
    """HyPP H3: four 2-GPU jobs per tenant; two events each needing 1,260 W."""
    a_jobs = tuple(job(n, "A", 2, 4_000 - 200 * (n - 1)) for n in range(1, 5))
    b_jobs = tuple(job(n, "B", 2, 4_100 - 200 * (n - 5)) for n in range(5, 9))
    return instance(
        TWO_NODES,
        (*a_jobs, *b_jobs),
        (event(1, 60, 120, 2_580), event(2, 180, 240, 2_580)),
        400,
    )


def c1(events: int = 1) -> EngineInputs:
    """Proportional C1 (and C2 with two events): A runs eight 2-GPU jobs on two nodes, B
    four on one of its two nodes; each event needs 1,680 W of the 6,000 W drawn."""
    a_jobs = tuple(job(n, "A", 2, 4_000 - 100 * (n - 1)) for n in range(1, 9))
    b_jobs = tuple(job(n, "B", 2, 3_950 - 100 * (n - 9)) for n in range(9, 13))
    return instance(
        (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 16, (2, 3))),
        (*a_jobs, *b_jobs),
        tuple(event(k + 1, 60 + 120 * k, 120 + 120 * k, 4_320) for k in range(events)),
        400,
    )


def c3() -> EngineInputs:
    """Proportional C3: one 8-GPU gang per tenant, equal draws; three events need 840 W."""
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 3_000), job(2, "B", 8, 3_000)),
        tuple(event(k + 1, 60 + 120 * k, 120 + 120 * k, 3_000) for k in range(3)),
        500,
    )


def a1() -> EngineInputs:
    """Astraea A1: A runs from time 0 and sheds alone at E0; B arrives at 100; E1 at 160."""
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 1_000), job(2, "B", 8, 1_500, submit_min=100)),
        (event(1, 30, 90, 480), event(2, 160, 220, 2_160)),
        400,
    )


def a2() -> EngineInputs:
    """Astraea A2: one node; J3 queues behind J0 until 100; the event at 160 needs 210 W."""
    return instance(
        (TenantSpec("A", 8, (0,)),),
        (job(0, "A", 4, 100), job(1, "A", 1, 2_000), job(3, "A", 4, 2_000)),
        (event(1, 160, 220, 1_080),),
        300,
    )


def ti1() -> EngineInputs:
    """Tiresias TI1: B's gang arrives at 200; five 60-minute events each need one gang."""
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 3_000), job(2, "B", 8, 3_000, submit_min=200)),
        tuple(event(k + 1, 300 + 200 * k, 360 + 200 * k, 2_160) for k in range(5)),
        1_300,
    )


def ec2() -> EngineInputs:
    """Equal-cap EC2: equal draws, unequal utilization. A (quota 16) runs four 2-GPU jobs
    on one of its two nodes, B (quota 8) four on its only node; the event needs 840 W."""
    a_jobs = tuple(job(n, "A", 2, 4_000 - 100 * (n - 1)) for n in range(1, 5))
    b_jobs = tuple(job(n, "B", 2, 3_950 - 100 * (n - 5)) for n in range(5, 9))
    return instance(
        (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 8, (2,))),
        (*a_jobs, *b_jobs),
        (event(1, 60, 120, 3_240),),
        300,
    )


def rv1() -> EngineInputs:
    """Random victim RV1: A one 8-GPU gang, B two 4-GPU jobs, C two 2-GPU jobs; three
    events each need 1,000 W of the 4,920 W drawn."""
    return instance(
        (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,)), TenantSpec("C", 8, (2,))),
        (
            job(1, "A", 8, 3_000),
            job(2, "B", 4, 3_000),
            job(3, "B", 4, 3_000),
            job(4, "C", 2, 3_000),
            job(5, "C", 2, 3_000),
        ),
        tuple(event(k + 1, 60 + 120 * k, 120 + 120 * k, 3_920) for k in range(3)),
        500,
    )


def th1() -> EngineInputs:
    """Themis TH1: A a long gang (3,000), B a short one (600); two events each need one."""
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 3_000), job(2, "B", 8, 600)),
        (event(1, 60, 120, 2_160), event(2, 180, 240, 2_160)),
        400,
    )


def th2() -> EngineInputs:
    """Themis TH2: five one-node tenants. A's long gang J6 queued behind J1 until 100,
    so A is worst off; B to E each run a 600-minute gang. The event at 160 needs one."""
    names = ("A", "B", "C", "D", "E")
    return instance(
        tuple(TenantSpec(name, 8, (index,)) for index, name in enumerate(names)),
        (
            job(1, "A", 8, 100),
            job(6, "A", 8, 3_000),
            *(job(index + 2, name, 8, 600) for index, name in enumerate(names[1:])),
        ),
        (event(1, 160, 220, 7_920),),
        300,
    )


def hm(windows: Sequence[tuple[int, int]]) -> EngineInputs:
    """HyPP memory horizons: one long gang per tenant, an event per (start, end) window,
    each needing one gang."""
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 30_000), job(2, "B", 8, 30_000)),
        tuple(event(n, start, end, 2_160) for n, (start, end) in enumerate(windows, 1)),
        windows[-1][1] + 60,
    )


def pl(j2_predicted_min: int = 3_000) -> EngineInputs:
    """Planner PL1 (PL2 with J2 mispredicted): J1 (2,500 min) from 1,000 and J2 (3,000
    min) from 0 both run at E1 (2,950 to 3,010); E2 (3,040 to 3,100) needs one gang only
    if J2 is still running."""
    j2 = job(2, "B", 8, 3_000)
    j2 = JobSpec(**{**asdict(j2), "predicted_service_ms": j2_predicted_min * MINUTE})
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 2_500, submit_min=1_000), j2),
        (event(1, 2_950, 3_010, 2_160), event(2, 3_040, 3_100, 2_160)),
        3_700,
    )


def pl_anchor(*, refill: bool = False) -> EngineInputs:
    """Planner anchor geometry: 3-hour events at 15:00 on consecutive days, each announced
    30 minutes ahead. J2 (2,220 min from 0) would finish at day 1, 13:00, before E2; J1
    (2,000 min from 10:00) runs through E2 whatever happens. With ``refill``, B's J3 (8
    GPUs, 1,000 min) waits behind J2 and would take its node as soon as J2 finishes."""
    waiting = (job(3, "B", 8, 1_000),) if refill else ()
    return instance(
        TWO_NODES,
        (job(1, "A", 8, 2_000, submit_min=600), job(2, "B", 8, 2_220), *waiting),
        (
            CurtailmentEvent(1, 870 * MINUTE, 900 * MINUTE, 1_080 * MINUTE, 2_160),
            CurtailmentEvent(2, 2_310 * MINUTE, 2_340 * MINUTE, 2_520 * MINUTE, 2_160),
        ),
        3_000,
    )
