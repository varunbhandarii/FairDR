"""Node wakes: cap-start order, reservations after admission, record power and deferrals."""

from dataclasses import replace
from itertools import pairwise

from fairdr.core.engine import create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.metrics.core import energy_mj
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import TransitionKind, TransitionReason
from fairdr.policies.api import Pause
from tests.fixtures.engine_cases import DEFAULT_POWER, Scripted, inputs, job

NODE_REASONS = {
    TransitionReason.NODE_DRAINED,
    TransitionReason.WAKE_STARTED,
    TransitionReason.WAKE_COMPLETED,
    TransitionReason.WAKE_CANCELLED,
}


def _node_records(sim) -> list[tuple[int, TransitionReason, int | None]]:
    return [
        (record.time_ms, record.reason, record.node_id)
        for record in records(sim).transitions
        if record.reason in NODE_REASONS
    ]


def test_cap_start_drains_before_it_cancels_a_wake_admitted_at_notice() -> None:
    # Event 1 drains B's node 2. During event 2's notice B's job wakes it: 1,600 W + 2,480 W
    # promised exceeds 3,300 W, but draining A's empty node 1 at cap start leaves 3,280 W.
    # Cap start must make that drain rather than cancel the wake it was admitted against.
    sim = create_sim(
        inputs(
            (job(1, "B", submit_ms=4_000, service_ms=1_000_000, gpus=8),),
            {"A": (0, 1), "B": (2,)},
            events=(
                CurtailmentEvent(1, 0, 1_000, 2_000, 1_600),
                CurtailmentEvent(2, 3_000, 10_000, 1_000_000, 3_300),
            ),
        ),
        Scripted(),
    )
    run_until(sim, 1_000_001)
    check(sim)
    assert _node_records(sim) == [
        (1_000, TransitionReason.NODE_DRAINED, 2),
        (4_000, TransitionReason.WAKE_STARTED, 2),
        (10_000, TransitionReason.NODE_DRAINED, 1),
        (304_000, TransitionReason.WAKE_COMPLETED, 2),
    ]
    assert observe_jobs(sim)[0].first_start_ms == 304_000
    assert records(sim).violations == ()


def test_a_job_admitted_off_its_wake_releases_the_reservation() -> None:
    # J (4 GPUs) wakes node 1 at 40 s; K frees node 0 at 100 s, before the wake ends, and J
    # starts there. Node 1's wake and its four reserved slots must be released, so the
    # 8-GPU L arriving at 400 s can wake node 1 instead of waiting for J to finish.
    sim = create_sim(
        inputs(
            (
                job(1, "A", service_ms=100_000, gpus=8),
                job(2, "A", submit_ms=40_000, service_ms=1_000_000, gpus=4),
                job(3, "A", submit_ms=400_000, service_ms=50_000, gpus=8),
            ),
            {"A": (0, 1)},
            events=(CurtailmentEvent(1, 10_000, 20_000, 30_000, 3_000),),
        ),
        Scripted(),
    )
    run_until(sim, 100_001)
    check(sim)
    assert not sim._wake_jobs
    assert int(sim._slot_reserved.max()) == -1
    run_until(sim, 1_200_000)
    check(sim)
    assert _node_records(sim) == [
        (20_000, TransitionReason.NODE_DRAINED, 1),
        (40_000, TransitionReason.WAKE_STARTED, 1),
        (100_000, TransitionReason.WAKE_CANCELLED, 1),
        (400_000, TransitionReason.WAKE_STARTED, 1),
        (700_000, TransitionReason.WAKE_COMPLETED, 1),
    ]
    assert [job.first_start_ms for job in observe_jobs(sim)] == [0, 100_000, 700_000]
    assert sim._reserved_w == sim._actual_w


def test_wake_records_chain_the_draw_so_the_log_reconstructs_energy() -> None:
    # Waking draw 1,000 W differs from the empty-node 800 W, so start, completion and
    # cancellation all change the facility draw and must log it before and after.
    sim = create_sim(
        inputs(
            (
                job(1, "A", service_ms=100_000, gpus=8),
                job(2, "A", submit_ms=40_000, service_ms=1_000_000, gpus=4),
                job(3, "A", submit_ms=400_000, service_ms=50_000, gpus=8),
            ),
            {"A": (0, 1)},
            events=(CurtailmentEvent(1, 10_000, 20_000, 30_000, 3_000),),
            power=replace(DEFAULT_POWER, waking_node_w=1_000),
        ),
        Scripted(),
    )
    horizon = 1_200_000
    run_until(sim, horizon)
    check(sim)
    log = records(sim)
    assert {record.reason for record in log.transitions} >= NODE_REASONS
    for previous, record in pairwise(log.transitions):
        assert record.power_before_w == previous.power_after_w
    assert energy_mj(log, horizon) == sim.energy_mj


def test_a_zero_length_wake_admits_its_job_in_the_same_pass() -> None:
    sim = create_sim(
        inputs(
            (job(1, "A", submit_ms=3_000, service_ms=1_000, gpus=8),),
            {"A": (0,)},
            events=(CurtailmentEvent(1, 0, 1_000, 2_000, 100),),
            power=replace(DEFAULT_POWER, wake_ms=0),
        ),
        Scripted(),
    )
    run_until(sim, 10_000)
    check(sim)
    assert _node_records(sim) == [
        (1_000, TransitionReason.NODE_DRAINED, 0),
        (3_000, TransitionReason.WAKE_STARTED, 0),
        (3_000, TransitionReason.WAKE_COMPLETED, 0),
    ]
    observed = observe_jobs(sim)[0]
    assert (observed.first_start_ms, observed.finish_ms) == (3_000, 4_000)


def test_a_zero_length_wake_resumes_its_paused_job_in_the_same_pass() -> None:
    # The job is paused at cap start and its node drained; at cap end its resume wakes it.
    sim = create_sim(
        inputs(
            (job(1, "A", service_ms=10_000, gpus=8),),
            {"A": (0,)},
            events=(CurtailmentEvent(1, 500, 1_000, 2_000, 100),),
            power=replace(DEFAULT_POWER, wake_ms=0),
        ),
        Scripted(signal=((1, (Pause(1),)),), resume_after_events=True),
    )
    run_until(sim, 20_000)
    check(sim)
    resumed = [r.time_ms for r in records(sim).transitions if r.reason is TransitionReason.RESUMED]
    assert resumed == [2_000]
    assert observe_jobs(sim)[0].finish_ms == 11_000


def test_a_head_deferred_for_its_wake_stays_deferred_until_the_cap_permits() -> None:
    # A's job 3 needs node 2 woken after cap start drains it; tenant B's arrivals during
    # the cap run dispatch passes. Job 3 must stay DEFERRED through them, with one defer
    # charge slice per pass boundary but no DEFERRED -> QUEUED -> DEFERRED flips.
    sim = create_sim(
        inputs(
            (
                job(1, "A", service_ms=6_000_000, gpus=8),
                job(2, "A", service_ms=600_000, gpus=8),
                job(3, "A", service_ms=1_200_000, gpus=8),
                *(job(10 + k, "B", submit_ms=(11 + 2 * k) * 60_000, gpus=1) for k in range(4)),
            ),
            {"A": (1, 2), "B": (0,)},
            events=(CurtailmentEvent(1, 300_000, 600_000, 1_200_000, 3_490),),
        ),
        Scripted(),
    )
    run_until(sim, 1_200_001)
    check(sim)
    job3 = [
        (record.time_ms, record.reason)
        for record in records(sim).transitions
        if record.job_id == 3 and record.kind is TransitionKind.JOB_STATE
    ]
    assert job3 == [
        (0, TransitionReason.ARRIVED),
        (600_000, TransitionReason.CAP_DEFERRED),
        (1_200_000, TransitionReason.DEFERRAL_CLEARED_AT_CAP_END),
    ]
    charged = sum(c.gpu_ms for c in records(sim).charges if c.job_id == 3 and c.kind == "defer")
    assert charged == 8 * 600_000
