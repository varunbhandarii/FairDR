"""Small engine scenarios: job builder, parameter-sheet power and scripted test policies."""

from dataclasses import dataclass

from fairdr.core import engine
from fairdr.core.engine import EngineInputs, Sim
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import DirectCharge, JobState, NodeSpec, PowerModelSpec
from fairdr.policies.api import Action, ClusterView, Resume
from fairdr.policies.backfill import deferred_reservation, easy_reservation

MINUTE = 60_000

DEFAULT_POWER = PowerModelSpec(
    gpu_tdp_w=300,
    bare_idle_w=30,
    allocated_idle_w=60,
    host_w=560,
    waking_node_w=800,
    wake_ms=300_000,
    drain_empty_nodes=True,
)
"""Parameter-sheet defaults: an empty node draws 800 W, a full active node 2,480 W."""


def job(
    job_id: int,
    tenant: str,
    *,
    submit_ms: int = 0,
    service_ms: int = 100_000,
    gpus: int = 1,
    interval_ms: int | None = None,
    stall_ms: int = 0,
    restore_ms: int = 0,
    permille: int = 800,
) -> JobSpec:
    return JobSpec(
        job_id,
        tenant,
        "user",
        submit_ms,
        service_ms,
        service_ms,
        gpus,
        1,
        interval_ms,
        stall_ms,
        restore_ms,
        permille,
        0,
    )


def inputs(
    jobs: tuple[JobSpec, ...],
    partitions: dict[str, tuple[int, ...]],
    *,
    events: tuple[CurtailmentEvent, ...] = (),
    power: PowerModelSpec = DEFAULT_POWER,
    horizon_ms: int = 10_000_000,
) -> EngineInputs:
    """Eight-GPU nodes; ``partitions`` maps each tenant to its node IDs."""
    tenants = tuple(TenantSpec(name, 8 * len(nodes), nodes) for name, nodes in partitions.items())
    nodes = tuple(
        NodeSpec(node, name, 8) for name, ids in sorted(partitions.items()) for node in ids
    )
    return EngineInputs(jobs, tenants, nodes, power, events, 0, horizon_ms)


@dataclass(frozen=True)
class Scripted:
    """Returns ``signal`` actions at an event's notice and ``headroom`` actions at given
    instants (each once); after events it can request every paused job's resume."""

    signal: tuple[tuple[int, tuple[Action, ...]], ...] = ()
    headroom: tuple[tuple[int, tuple[Action, ...]], ...] = ()
    resume_after_events: bool = False

    @property
    def name(self) -> str:
        return "scripted"

    def init_state(self, tenants: object) -> frozenset[str]:
        return frozenset()

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: frozenset[str]
    ) -> tuple[list[Action], frozenset[str]]:
        key = f"signal:{event.event_id}"
        if key in state:
            return [], state
        actions = next((acts for eid, acts in self.signal if eid == event.event_id), ())
        return list(actions), state | {key}

    def on_headroom(
        self, view: ClusterView, state: frozenset[str]
    ) -> tuple[list[Action], frozenset[str]]:
        key = f"headroom:{view.now_ms}"
        actions: list[Action] = []
        if key not in state:
            actions = list(next((acts for t, acts in self.headroom if t == view.now_ms), ()))
        if self.resume_after_events and view.active_event is None:
            actions += [Resume(j.job_id) for j in view.jobs if j.state is JobState.PAUSED]
        return actions, state | {key}

    def on_charge(self, charge: DirectCharge, state: frozenset[str]) -> frozenset[str]:
        return state


def assert_reservations_match(sim: Sim) -> None:
    """Every tenant head blocked for resources gets the same EASY reservation from the
    engine's columns and from the policy view (the view carries no diagnostic holds), and
    so does every DEFERRED head under ``deferred_backfill: "reserved"``."""
    view = engine._view(sim)
    for tenant in sorted(sim._tenant_waiting):
        head = engine._waiting_head(sim, tenant)
        if head is None:
            continue
        job_id = sim._jobs[head].job_id
        if engine._state(sim, head) is JobState.DEFERRED:
            if sim.inputs.deferred_backfill == "reserved":
                expected = deferred_reservation(view, job_id)
                assert engine._deferred_reservation(sim, head) == expected
            continue
        if engine._placement(sim, head) is not None or job_id in sim._wake_jobs:
            continue
        assert engine._head_reservation(sim, head) == easy_reservation(view, job_id)
