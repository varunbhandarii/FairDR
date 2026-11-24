"""Execution holds follow the Perturbation contract: checked at their own start instant,
leaving periodic checkpoints intact, and keeping the run digestible."""

import pytest

from fairdr.core.engine import (
    InvalidForkError,
    create_sim,
    digest,
    fork,
    observe_jobs,
    records,
    run_until,
    snapshot,
)
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import Perturbation, TransitionKind, TransitionReason
from tests.fixtures.engine_cases import Scripted, inputs, job


def _hold(*job_ids: int, duration_ms: int, offsets: tuple[int, ...] = ()) -> Perturbation:
    return Perturbation(job_ids, duration_ms, "execution_hold", offsets)


def _hold_records(sim) -> list[tuple[int, TransitionReason, int | None]]:
    return [
        (record.time_ms, record.reason, record.job_id)
        for record in records(sim).transitions
        if record.kind is TransitionKind.HOLD or record.reason is TransitionReason.INVALID_STATE
    ]


def _checkpoint_starts(sim) -> list[int]:
    return [
        record.time_ms
        for record in records(sim).transitions
        if record.reason is TransitionReason.PERIODIC_CHECKPOINT_STARTED
    ]


def test_a_job_queued_at_the_fork_is_held_once_it_runs() -> None:
    # J2 waits behind J1 until 100 ms; its hold starts at fork + 60 = 110 ms.
    sim = create_sim(
        inputs(
            (job(1, "A", service_ms=100, gpus=8), job(2, "A", service_ms=100, gpus=8)),
            {"A": (0,)},
        ),
        Scripted(),
    )
    run_until(sim, 50)
    held = fork(snapshot(sim), perturb=_hold(2, duration_ms=10, offsets=(60,)))
    run_until(held, 400)
    check(held)
    assert _hold_records(held) == [
        (110, TransitionReason.HOLD_STARTED, 2),
        (120, TransitionReason.HOLD_ENDED, 2),
    ]
    assert observe_jobs(held)[1].finish_ms == 210


def test_work_left_is_judged_at_the_hold_start_not_predicted_at_the_fork() -> None:
    # With 10 ms intervals and 5 ms stalls the job has progress 30 of 45 at 45 ms, although
    # progress at the fork plus the offset reaches its service.
    sim = create_sim(
        inputs((job(1, "A", service_ms=45, interval_ms=10, stall_ms=5, gpus=8),), {"A": (0,)}),
        Scripted(),
    )
    run_until(sim, 1)
    held = fork(snapshot(sim), perturb=_hold(1, duration_ms=3, offsets=(44,)))
    run_until(held, 200)
    check(held)
    assert _hold_records(held) == [
        (45, TransitionReason.HOLD_STARTED, 1),
        (48, TransitionReason.HOLD_ENDED, 1),
    ]


def test_a_job_not_running_at_its_hold_start_gets_a_logged_no_op() -> None:
    # The job finishes at 100 ms, before its hold would start at 150 ms.
    sim = create_sim(inputs((job(1, "A", service_ms=100, gpus=8),), {"A": (0,)}), Scripted())
    run_until(sim, 10)
    held = fork(snapshot(sim), perturb=_hold(1, duration_ms=5, offsets=(140,)))
    run_until(held, 300)
    check(held)
    assert _hold_records(held) == [(150, TransitionReason.INVALID_STATE, 1)]
    assert observe_jobs(held)[0].finish_ms == 100
    assert int(held._hold_until.max()) == -1
    digest(held)


def test_fork_time_validation_keeps_ids_tenants_offsets_and_the_cap_free_window() -> None:
    sim = create_sim(
        inputs(
            (job(1, "A", gpus=4), job(2, "A", gpus=4)),
            {"A": (0,)},
            events=(CurtailmentEvent(1, 500, 600, 700, 10_000),),
        ),
        Scripted(),
    )
    run_until(sim, 10)
    snap = snapshot(sim)
    for build, message in (
        (lambda: _hold(9, duration_ms=5), "name a job"),
        (lambda: _hold(1, 2, duration_ms=5), "one held job per tenant"),
        (lambda: _hold(1, duration_ms=5, offsets=(500,)), "cap-free"),
    ):
        with pytest.raises(InvalidForkError, match=message):
            fork(snap, perturb=build())
    # A malformed hold is rejected by the record or by the fork; either is a ValueError.
    for build, message in (
        (lambda: _hold(1, duration_ms=5, offsets=(-1,)), "offset"),
        (lambda: _hold(1, duration_ms=0), "positive"),
    ):
        with pytest.raises(ValueError, match=message):
            fork(snap, perturb=build())


def test_a_later_hold_keeps_the_periodic_checkpoints_before_it() -> None:
    sim = create_sim(
        inputs(
            (job(1, "A", service_ms=10_000, interval_ms=1_000, stall_ms=10, gpus=8),), {"A": (0,)}
        ),
        Scripted(),
    )
    run_until(sim, 1)
    plain = fork(snapshot(sim))
    held = fork(snapshot(sim), perturb=_hold(1, duration_ms=100, offsets=(1_499,)))
    for branch in (plain, held):
        run_until(branch, 20_000)
        check(branch)
    assert len(_checkpoint_starts(plain)) == len(_checkpoint_starts(held)) == 9
    assert observe_jobs(plain)[0].finish_ms == 10_090
    assert observe_jobs(held)[0].finish_ms == 10_190


def test_a_checkpoint_due_at_the_hold_start_runs_when_the_hold_ends() -> None:
    sim = create_sim(
        inputs(
            (job(1, "A", service_ms=10_000, interval_ms=1_000, stall_ms=10, gpus=8),), {"A": (0,)}
        ),
        Scripted(),
    )
    run_until(sim, 1_000)  # the first periodic checkpoint is due at this instant
    held = fork(snapshot(sim), perturb=_hold(1, duration_ms=100))
    run_until(held, 20_000)
    check(held)
    assert _checkpoint_starts(held)[:2] == [1_100, 2_110]
    assert len(_checkpoint_starts(held)) == 9
    assert observe_jobs(held)[0].finish_ms == 10_190


def test_a_held_run_stays_digestible_with_integer_record_times() -> None:
    sim = create_sim(inputs((job(1, "A", service_ms=100),), {"A": (0,)}), Scripted())
    run_until(sim, 10)
    held = fork(snapshot(sim), perturb=_hold(1, duration_ms=5))
    run_until(held, 200)
    assert len(digest(held)) == 32
    assert all(type(record.time_ms) is int for record in records(held).transitions)
    assert type(held.now_ms) is int
