"""Random runs with node draining, wakes and periodic checkpoints under a random-action
policy. After every step the engine invariants hold, the incremental admission guard equals
the shared ``projected_admission_w`` on the engine's own placement or wake reservation, and
restored and forked copies continue identically."""

import hashlib
from dataclasses import dataclass, replace

from hypothesis import given, settings
from hypothesis import strategies as st

from fairdr.core import engine
from fairdr.core.engine import (
    EngineInputs,
    Sim,
    create_sim,
    digest,
    fork,
    records,
    restore,
    run_until,
    snapshot,
)
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import DirectCharge, JobState, NodeSpec, PowerModelSpec
from fairdr.policies.api import Action, CancelPause, ClusterView, Defer, Pause, Resume
from fairdr.policies.common import projected_admission_w
from tests.fixtures.engine_cases import assert_reservations_match

ALLOCATED = (JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING)


@dataclass(frozen=True)
class HashedActions:
    """Deterministic pseudo-random actions keyed by (seed, time, callback count)."""

    seed: int

    @property
    def name(self) -> str:
        return "hashed-actions"

    def init_state(self, tenants: object) -> int:
        return 0

    def _actions(self, view: ClusterView, state: int, tag: str) -> list[Action]:
        key = f"{self.seed}|{view.now_ms}|{state}|{tag}".encode()
        x = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        jobs = sorted(view.jobs, key=lambda job: job.job_id)
        allocated = [job for job in jobs if job.state in ALLOCATED]
        paused = [job for job in jobs if job.state is JobState.PAUSED]
        waiting = [job for job in jobs if job.state in (JobState.QUEUED, JobState.DEFERRED)]
        actions: list[Action] = []
        if allocated and x % 3 == 0:
            actions.append(Pause(allocated[(x >> 4) % len(allocated)].job_id))
        if paused and (x >> 8) % 2 == 0:
            actions.append(Resume(paused[(x >> 12) % len(paused)].job_id))
        if waiting and (x >> 16) % 4 == 0:
            actions.append(Defer(waiting[0].job_id))
        if waiting and (x >> 18) % 5 == 0:
            actions.append(Resume(waiting[0].job_id))
        if view.pause_plans and (x >> 20) % 4 == 0:
            actions.append(CancelPause(view.pause_plans[0].job_id))
        if view.active_event is None:
            actions += [Resume(job.job_id) for job in paused]
        return actions

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: int
    ) -> tuple[list[Action], int]:
        return self._actions(view, state, f"signal{event.event_id}"), state + 1

    def on_headroom(self, view: ClusterView, state: int) -> tuple[list[Action], int]:
        return self._actions(view, state, "headroom"), state + 1

    def on_charge(self, charge: DirectCharge, state: int) -> int:
        return state


@st.composite
def draining_instances(draw: st.DrawFn) -> EngineInputs:
    tenants, nodes, next_node = [], [], 0
    for name in ("A", "B", "C")[: draw(st.integers(1, 3))]:
        ids = tuple(range(next_node, next_node + draw(st.integers(1, 3))))
        next_node += len(ids)
        tenants.append(TenantSpec(name, 8 * len(ids), ids))
        nodes += [NodeSpec(node, name, 8) for node in ids]
    bare = draw(st.integers(0, 40))
    power = PowerModelSpec(
        300,
        bare,
        draw(st.integers(bare, 90)),
        draw(st.sampled_from((0, 100, 560))),
        draw(st.sampled_from((0, 300, 800, 1500))),
        draw(st.sampled_from((0, 1, 5, 20))),
        True,
    )
    jobs = []
    for job_id in range(draw(st.integers(1, 12))):
        tenant = draw(st.sampled_from(tenants))
        service = draw(st.integers(1, 60))
        jobs.append(
            JobSpec(
                job_id,
                tenant.tenant,
                "u",
                draw(st.integers(0, 60)),
                service,
                service,
                draw(st.sampled_from([g for g in (1, 2, 4, 8, 12, 16) if g <= tenant.quota_gpus])),
                1,
                draw(st.sampled_from((None, 3, 7, 15))),
                draw(st.sampled_from((0, 1, 2, 5))),
                draw(st.sampled_from((0, 1, 4))),
                draw(st.integers(300, 1000)),
                0,
            )
        )
    peak = sum(power.host_w + 8 * 300 for _ in nodes)
    events, cursor = [], 0
    for event_id in range(draw(st.integers(0, 3))):
        notice = cursor + draw(st.integers(0, 40))
        start = notice + draw(st.sampled_from((0, 1, 2, 5, 10)))
        end = start + draw(st.integers(1, 30))
        events.append(CurtailmentEvent(event_id, notice, start, end, draw(st.integers(0, peak))))
        cursor = end
    jobs = [
        replace(job, scheduler_estimate_ms=draw(st.sampled_from((None, job.service_ms, 7, 40))))
        for job in jobs
    ]
    dispatch = draw(st.sampled_from(("fifo", "easy")))
    deferred = draw(st.sampled_from(("blocked", "reserved"))) if dispatch == "easy" else "blocked"
    return EngineInputs(
        tuple(jobs), tuple(tenants), tuple(nodes), power, tuple(events), 0, 300, dispatch, deferred
    )


def _guard_matches_shared_preview(sim: Sim) -> None:
    guard = engine._admission_guard(sim)
    if guard is None:
        return
    deadline, target = guard
    view = engine._view(sim)
    for index, job in enumerate(sim._jobs):
        if engine._state(sim, index) not in (JobState.QUEUED, JobState.DEFERRED, JobState.PAUSED):
            continue
        placement = engine._placement(sim, index) or engine._wake_reservation(sim, index)
        if placement is None:
            continue
        shared = projected_admission_w(view, job.job_id, placement, deadline_ms=deadline)
        assert engine._projected_admission(sim, index, placement, deadline) == shared
        assert engine._fits_power(sim, index, placement) is (shared <= target)


@settings(deadline=None)
@given(
    inputs=draining_instances(),
    seed=st.integers(0, 2**32),
    cuts=st.lists(st.integers(1, 299), max_size=25, unique=True),
    copied=st.sets(st.integers(0, 24)),
)
def test_draining_runs_keep_invariants_and_the_shared_guard(
    inputs: EngineInputs, seed: int, cuts: list[int], copied: set[int]
) -> None:
    sim = create_sim(inputs, HashedActions(seed))
    boundaries = [*sorted(cuts), inputs.horizon_ms]
    for position, boundary in enumerate(boundaries):
        if position in copied:
            copies = (restore(snapshot(sim)), fork(snapshot(sim)))
            run_until(sim, boundary)
            for copy in copies:
                run_until(copy, boundary)
                assert digest(copy) == digest(sim)
                assert records(copy) == records(sim)
        else:
            run_until(sim, boundary)
        check(sim)
        _guard_matches_shared_preview(sim)
        if inputs.dispatch == "easy":
            assert_reservations_match(sim)
