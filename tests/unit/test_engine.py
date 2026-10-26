"""Engine lifecycle, checkpoint, snapshot and validation tests owned by Anuj."""

from dataclasses import dataclass
from decimal import Decimal

import numpy as np
import pytest

from fairdr.config import FairDRConfig
from fairdr.core.engine import (
    EngineInputs,
    InvalidInputError,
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
from fairdr.policies.api import Action, ClusterView, Pause, Resume
from fairdr.policies.fairdr import FairDR

MINUTE = 60_000


@dataclass(frozen=True)
class PassivePolicy:
    @property
    def name(self) -> str:
        return "passive-test"

    def init_state(self, tenants: object) -> tuple[int, ...]:
        return ()

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: tuple[int, ...]
    ) -> tuple[list[Action], tuple[int, ...]]:
        return [], state

    def on_headroom(
        self, view: ClusterView, state: tuple[int, ...]
    ) -> tuple[list[Action], tuple[int, ...]]:
        return [], state

    def on_charge(self, charge: DirectCharge, state: tuple[int, ...]) -> tuple[int, ...]:
        return state


@dataclass(frozen=True)
class PauseOnePolicy(PassivePolicy):
    @property
    def name(self) -> str:
        return "pause-one-test"

    def on_signal(
        self,
        view: ClusterView,
        event: CurtailmentEvent,
        state: tuple[int, ...],
    ) -> tuple[list[Action], tuple[int, ...]]:
        return [Pause(1)], state

    def on_headroom(
        self, view: ClusterView, state: tuple[int, ...]
    ) -> tuple[list[Action], tuple[int, ...]]:
        paused = [job.job_id for job in view.jobs if job.state is JobState.PAUSED]
        return [Resume(job_id) for job_id in paused], state


def _job(job_id: int, tenant: str, gpus: int, service: int, submit: int = 0) -> JobSpec:
    return JobSpec(
        job_id, tenant, "u", submit, service, service, gpus, 1, None, MINUTE, 2 * MINUTE, 800, 0
    )


def _inputs(*, events: tuple[CurtailmentEvent, ...] = ()) -> EngineInputs:
    return EngineInputs(
        (
            _job(1, "A", 4, 120 * MINUTE),
            _job(2, "A", 4, 60 * MINUTE),
            _job(3, "B", 8, 180 * MINUTE),
            _job(4, "B", 8, 30 * MINUTE),
        ),
        (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,))),
        (NodeSpec(0, "A", 8), NodeSpec(1, "B", 8)),
        PowerModelSpec(300, 30, 30, 0, 0, 0, False),
        events,
        0,
        1_000 * MINUTE,
    )


def test_fifo_lifecycle_and_half_open_boundary() -> None:
    sim = create_sim(_inputs(), PassivePolicy())
    run_until(sim, 0)
    assert all(job.state is JobState.NOT_ARRIVED for job in observe_jobs(sim))
    run_until(sim, 1)
    assert [job.state for job in observe_jobs(sim)] == [
        JobState.RUNNING,
        JobState.RUNNING,
        JobState.RUNNING,
        JobState.QUEUED,
    ]
    run_until(sim, 60 * MINUTE)
    assert observe_jobs(sim)[1].state is JobState.RUNNING
    run_until(sim, 60 * MINUTE + 1)
    assert observe_jobs(sim)[1].state is JobState.DONE
    check(sim)


def test_toy1_fairdr_checkpoint_pause_restore_and_deferral() -> None:
    event = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 2_688)
    policy = FairDR(FairDRConfig(eta=Decimal(0)))
    sim = create_sim(_inputs(events=(event,)), policy)
    run_until(sim, 300 * MINUTE)
    observations = {job.job_id: job for job in observe_jobs(sim)}
    assert {job_id: job.finish_ms for job_id, job in observations.items()} == {
        1: 120 * MINUTE,
        2: 60 * MINUTE,
        3: 243 * MINUTE,
        4: 273 * MINUTE,
    }
    charges = [
        (
            charge.job_id,
            charge.kind,
            charge.interval_start_ms,
            charge.interval_end_ms,
            charge.gpu_ms,
        )
        for charge in records(sim).charges
    ]
    assert charges == [
        (3, "signal_checkpoint", 49 * MINUTE, 50 * MINUTE, 480_000),
        (3, "pause", 50 * MINUTE, 60 * MINUTE, 4_800_000),
        (4, "defer", 50 * MINUTE, 60 * MINUTE, 4_800_000),
        (3, "pause", 60 * MINUTE, 110 * MINUTE, 24_000_000),
        (4, "defer", 60 * MINUTE, 110 * MINUTE, 24_000_000),
        (3, "restore", 110 * MINUTE, 112 * MINUTE, 960_000),
    ]
    assert records(sim).violations == ()
    check(sim)


def test_snapshot_restore_digest_and_observation_are_neutral() -> None:
    event = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 2_688)
    sim = create_sim(_inputs(events=(event,)), FairDR(FairDRConfig(eta=Decimal(0))))
    run_until(sim, 40 * MINUTE)
    before = digest(sim)
    observe_jobs(sim)
    records(sim)
    snap = snapshot(sim)
    assert digest(sim) == before
    left, right = restore(snap), restore(snap)
    for left_array, right_array in zip(
        (value for value in left.__dict__.values() if isinstance(value, np.ndarray)),
        (value for value in right.__dict__.values() if isinstance(value, np.ndarray)),
        strict=True,
    ):
        assert not np.shares_memory(left_array, right_array)
    run_until(left, 300 * MINUTE)
    run_until(right, 300 * MINUTE)
    assert digest(left) == digest(right)
    dropped = fork(snap, drop_event=1)
    run_until(dropped, 300 * MINUTE)
    assert observe_jobs(dropped)[2].finish_ms == 180 * MINUTE


def test_phase2_validation_rejects_bad_capacity() -> None:
    inputs = _inputs()
    bad = EngineInputs(
        inputs.jobs,
        (TenantSpec("A", 7, (0,)), inputs.tenants[1]),
        inputs.nodes,
        inputs.power,
        (),
        0,
        inputs.horizon_ms,
    )
    with pytest.raises(InvalidInputError, match="quota"):
        create_sim(bad, PassivePolicy())


def test_short_notice_rolls_back_and_stale_completion_cannot_finish_job() -> None:
    job = JobSpec(1, "A", "u", 0, 10 * MINUTE, 10 * MINUTE, 8, 1, None, 2 * MINUTE, MINUTE, 800, 0)
    inputs = EngineInputs(
        (job,),
        (TenantSpec("A", 8, (0,)),),
        (NodeSpec(0, "A", 8),),
        PowerModelSpec(300, 30, 30, 0, 0, 0, False),
        (CurtailmentEvent(1, 5 * MINUTE, 6 * MINUTE, 8 * MINUTE, 240),),
        0,
        30 * MINUTE,
    )
    sim = create_sim(inputs, PauseOnePolicy())
    run_until(sim, 30 * MINUTE)
    job_out = observe_jobs(sim)[0]
    assert (job_out.finish_ms, job_out.executed_ms, job_out.rollback_ms) == (
        19 * MINUTE,
        16 * MINUTE,
        6 * MINUTE,
    )
    assert [(charge.kind, charge.duration_ms) for charge in records(sim).charges] == [
        ("rollback", 6 * MINUTE),
        ("pause", 2 * MINUTE),
        ("restore", MINUTE),
    ]
    check(sim)


def test_fourteen_gpu_job_uses_one_whole_node_and_best_fit_remainder() -> None:
    job = JobSpec(1, "A", "u", 0, MINUTE, MINUTE, 14, 2, None, 0, 0, 800, 0)
    inputs = EngineInputs(
        (job,),
        (TenantSpec("A", 16, (0, 1)),),
        (NodeSpec(0, "A", 8), NodeSpec(1, "A", 8)),
        PowerModelSpec(300, 30, 30, 0, 0, 0, False),
        (),
        0,
        2 * MINUTE,
    )
    sim = create_sim(inputs, PassivePolicy())
    run_until(sim, 1)
    admitted = next(
        record for record in records(sim).transitions if record.reason.value == "admitted"
    )
    assert admitted.allocation_after == tuple(
        [(0, slot) for slot in range(8)] + [(1, slot) for slot in range(6)]
    )
    check(sim)
