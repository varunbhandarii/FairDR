"""The invariant checks catch record power, reservation and GPU-time inconsistencies that
the engine's own running totals would not reveal."""

from dataclasses import replace

import pytest

from fairdr.core.engine import Sim, _write, create_sim, run_until
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import TransitionReason
from tests.fixtures.engine_cases import Scripted, inputs, job


def _woken() -> Sim:
    """A run with a drain, a wake, a cancelled wake and an admission on the woken node."""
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
    run_until(sim, 1_200_000)
    check(sim)
    return sim


def test_a_record_with_a_wrong_power_before_is_rejected() -> None:
    sim = _woken()
    position = next(
        i
        for i, record in enumerate(sim._transitions)
        if record.reason is TransitionReason.WAKE_STARTED
    )
    record = sim._transitions[position]
    sim._transitions[position] = replace(record, power_before_w=record.power_after_w)
    with pytest.raises(AssertionError, match="power_before"):
        check(sim)


def test_a_reservation_without_a_pending_wake_is_rejected() -> None:
    sim = _woken()
    running = next(job.job_id for job in sim._jobs if job.job_id == 3)
    with _write(sim._slot_reserved):
        sim._slot_reserved[1, 7] = running
    with pytest.raises(AssertionError):
        check(sim)


def test_gpu_time_is_checked_against_the_log_not_its_own_partition() -> None:
    sim = _woken()
    # Shifting one unit between the two accumulators keeps allocated == executed + idle.
    with _write(sim._allocated_time, sim._idle_allocated_time):
        sim._allocated_time[0] += 1
        sim._idle_allocated_time[0] += 1
    with pytest.raises(AssertionError):
        check(sim)


def test_energy_is_checked_against_the_replayed_record_power() -> None:
    sim = _woken()
    sim.energy_mj += 1
    with pytest.raises(AssertionError, match="Energy"):
        check(sim)
