"""A periodic checkpoint triggers a dispatch pass only where the pass could matter: under
an announced or active cap, or while a paused job makes the pass call the policy."""

from fairdr.core.engine import EngineInputs, create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import NodeSpec, PowerModelSpec, TransitionReason
from tests.fixtures.engine_cases import Scripted


def _job(job_id: int, *, submit_ms: int = 0, interval_ms: int | None = None) -> JobSpec:
    return JobSpec(job_id, "A", "u", submit_ms, 100, 100, 8, 1, interval_ms, 2, 0, 800, 0)


def _inputs(events: tuple[CurtailmentEvent, ...] = ()) -> EngineInputs:
    # J1 fills the only node and checkpoints every 10 ms of progress (2 ms stall); J2 waits.
    return EngineInputs(
        (_job(1, interval_ms=10), _job(2, submit_ms=1)),
        (TenantSpec("A", 8, (0,)),),
        (NodeSpec(0, "A", 8),),
        PowerModelSpec(300, 30, 60, 560, 800, 300_000, False),
        events,
        0,
        1_000,
    )


def _rejected(sim) -> list[int]:
    return [
        record.time_ms
        for record in records(sim).transitions
        if record.reason is TransitionReason.NO_RESOURCES
    ]


def test_an_uncapped_periodic_checkpoint_runs_no_dispatch_pass() -> None:
    sim = create_sim(_inputs(), Scripted())
    run_until(sim, 500)
    check(sim)
    # J2 is rejected once, at its arrival; the nine checkpoint ends repeat nothing.
    assert _rejected(sim) == [1]
    assert observe_jobs(sim)[1].first_start_ms == 118


def test_a_periodic_checkpoint_under_a_cap_still_runs_the_pass() -> None:
    # Announced at 20 ms, active 40-60 ms: the checkpoint ends at 24, 36 and 48 ms fall in
    # the event and run passes (60 ms is also the cap end's pass); those after it do not.
    sim = create_sim(_inputs((CurtailmentEvent(1, 20, 40, 60, 10_000),)), Scripted())
    run_until(sim, 500)
    check(sim)
    assert _rejected(sim) == [1, 20, 24, 36, 40, 48, 60]
