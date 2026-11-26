"""Random runs with backfill behind DEFERRED heads (``deferred_backfill: "reserved"``).

* With accurate estimates, a deferred head never starts later than the reservation of the
  last pass in which it was deferred, also when its tenant's jobs paused at the notice
  resume at the event's end ahead of it.
* Every admission under an active cap, backfilled or not, keeps the reserved draw within
  the cap, under either setting.
* Runs are deterministic, and restored or forked copies continue with the same digest.

The shared preview's reservation equals the engine's at every step of the draining runs
and of the engine state machine (``assert_reservations_match``).
"""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any
from unittest import mock

from hypothesis import given, settings
from hypothesis import strategies as st

from fairdr.core import engine
from fairdr.core.engine import (
    EngineInputs,
    Sim,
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
from fairdr.model.records import Allocation, DirectCharge, JobState, NodeSpec, PowerModelSpec
from fairdr.policies.api import Action, ClusterView, Defer, Pause, Resume
from tests.fixtures.engine_cases import assert_reservations_match
from tests.property.test_draining_runs import HashedActions, draining_instances

HORIZON = 400


@dataclass(frozen=True)
class Holds:
    """Deterministic pseudo-random ``Defer`` and ``Resume`` of queue heads, and at the
    notice ``Pause`` of allocated jobs; never resumes a paused job, so the engine resumes
    them all at the event's end."""

    seed: int

    @property
    def name(self) -> str:
        return "holds"

    def init_state(self, tenants: object) -> int:
        return 0

    def _actions(self, view: ClusterView, state: int) -> list[Action]:
        key = f"{self.seed}|{view.now_ms}|{state}".encode()
        x = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        waiting = sorted(
            (job for job in view.jobs if job.state in (JobState.QUEUED, JobState.DEFERRED)),
            key=lambda job: (job.submit_ms, job.job_id),
        )
        actions: list[Action] = []
        if waiting and x % 3 == 0:
            actions.append(Defer(waiting[(x >> 4) % len(waiting)].job_id))
        if waiting and (x >> 8) % 4 == 0:
            actions.append(Resume(waiting[(x >> 12) % len(waiting)].job_id))
        return actions

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: int
    ) -> tuple[list[Action], int]:
        pauses: list[Action] = []
        for job in sorted(view.jobs, key=lambda job: job.job_id):
            key = f"{self.seed}|pause|{job.job_id}".encode()
            if job.state in ALLOCATED and hashlib.sha256(key).digest()[0] % 2 == 0:
                pauses.append(Pause(job.job_id))
        return [*pauses, *self._actions(view, state)], state + 1

    def on_headroom(self, view: ClusterView, state: int) -> tuple[list[Action], int]:
        return self._actions(view, state), state + 1

    def on_charge(self, charge: DirectCharge, state: int) -> int:
        return state


ALLOCATED = (JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING)


@st.composite
def exact_instances(draw: st.DrawFn) -> EngineInputs:
    """EASY with deferred backfill, one event, draining off, no checkpoint stalls (so a
    pause keeps its progress), and every scheduler estimate equal to the service: the
    reservations are exact."""
    tenants, nodes, next_node = [], [], 0
    for name in ("A", "B", "C")[: draw(st.integers(1, 3))]:
        ids = tuple(range(next_node, next_node + draw(st.integers(1, 4))))
        next_node += len(ids)
        tenants.append(TenantSpec(name, 8 * len(ids), ids))
        nodes += [NodeSpec(node, name, 8) for node in ids]
    bare = draw(st.integers(0, 40))
    power = PowerModelSpec(300, bare, draw(st.integers(bare, 90)), 560, 800, 0, False)
    jobs = []
    for job_id in range(draw(st.integers(1, 24))):
        tenant = draw(st.sampled_from(tenants))
        service = draw(st.integers(1, 80))
        sizes = [g for g in (1, 1, 2, 2, 4, 8, 16, 32) if g <= tenant.quota_gpus]
        gpus = draw(st.sampled_from(sizes))
        jobs.append(
            JobSpec(
                job_id,
                tenant.tenant,
                "u",
                draw(st.integers(0, 120)),
                service,
                service,
                gpus,
                1,
                None,
                0,
                draw(st.sampled_from((0, 0, 3, 10))),
                draw(st.integers(300, 1000)),
                0,
                service,
            )
        )
    peak = sum(power.host_w + 8 * 300 for _ in nodes)
    notice = draw(st.integers(0, 40))
    start = notice + draw(st.integers(0, 10))
    end = start + draw(st.integers(1, 160))
    event = CurtailmentEvent(0, notice, start, end, draw(st.integers(peak // 4, peak)))
    return EngineInputs(
        tuple(jobs), tuple(tenants), tuple(nodes), power, (event,), 0, HORIZON, "easy", "reserved"
    )


def _recording(sim: Sim) -> tuple[dict[int, int | None], Callable[..., Any]]:
    """A wrapper of ``_backfill_deferred`` that records, for each deferred head, the shadow
    time ``T`` of the latest pass in which it was deferred."""
    shadows: dict[int, int | None] = {}
    original = engine._backfill_deferred

    def wrapped(state: Sim, tenant: str, head: int) -> None:
        if state is sim:
            reservation = engine._deferred_reservation(state, head)
            shadows[state._jobs[head].job_id] = (
                None if reservation is None else reservation.start_ms
            )
        original(state, tenant, head)

    return shadows, wrapped


@settings(deadline=None)
@given(inputs=exact_instances(), seed=st.integers(0, 2**32))
def test_a_deferred_head_never_starts_after_its_last_reservation(
    inputs: EngineInputs, seed: int
) -> None:
    sim = create_sim(inputs, Holds(seed))
    shadows, wrapped = _recording(sim)
    with mock.patch.object(engine, "_backfill_deferred", wrapped):
        for boundary in range(20, HORIZON + 1, 20):
            run_until(sim, boundary)
            check(sim)
            assert_reservations_match(sim)
    starts = {obs.job_id: obs.first_start_ms for obs in observe_jobs(sim)}
    for job_id, shadow in shadows.items():
        if shadow is None:
            continue
        start = starts[job_id]
        assert (start is not None and start <= shadow) or (start is None and shadow >= HORIZON)


def _guarded_admissions(sim: Sim) -> Callable[..., Any]:
    original = engine._admit

    def wrapped(state: Sim, index: int, allocation: Allocation) -> None:
        original(state, index, allocation)
        if state is sim and state._active is not None:
            assert engine._power(state, True) <= state._events[state._active].target_w

    return wrapped


@settings(deadline=None)
@given(
    inputs=draining_instances(),
    seed=st.integers(0, 2**32),
    deferred=st.sampled_from(("blocked", "reserved")),
)
def test_admissions_under_an_active_cap_keep_the_reserved_draw_within_it(
    inputs: EngineInputs, seed: int, deferred: str
) -> None:
    scenario = replace(inputs, dispatch="easy", deferred_backfill=deferred)
    sim = create_sim(scenario, HashedActions(seed))
    with mock.patch.object(engine, "_admit", _guarded_admissions(sim)):
        run_until(sim, scenario.horizon_ms)
    check(sim)


@settings(deadline=None)
@given(
    inputs=draining_instances(),
    seed=st.integers(0, 2**32),
    cut=st.integers(1, 299),
)
def test_reserved_runs_are_deterministic_and_continue_from_copies(
    inputs: EngineInputs, seed: int, cut: int
) -> None:
    scenario = replace(inputs, dispatch="easy", deferred_backfill="reserved")
    first, second = (
        create_sim(scenario, HashedActions(seed)),
        create_sim(scenario, HashedActions(seed)),
    )
    run_until(first, cut)
    copies = (restore(snapshot(first)), fork(snapshot(first)))
    for sim in (first, second, *copies):
        run_until(sim, scenario.horizon_ms)
    for sim in (second, *copies):
        assert digest(sim) == digest(first)
        assert records(sim) == records(first)
