"""Under FIFO, a periodic checkpoint triggers a dispatch pass only where the pass could
matter: under an announced or active cap, or while a paused job makes the pass call the
policy. Under EASY it always does, since a reservation moves when a job outlives its
estimate."""

from dataclasses import replace

from fairdr.core.engine import EngineInputs, create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import NodeSpec, PowerModelSpec, TransitionReason
from tests.fixtures.engine_cases import DEFAULT_POWER, Scripted, inputs, job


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


def test_an_uncapped_periodic_checkpoint_still_runs_the_pass_under_easy() -> None:
    # One node. J1 (4 GPUs, estimated at 30 s, runs 100 s) checkpoints every 20 s of work
    # with a 1 s stall; H (8 GPUs) waits for the whole node. C (2 GPUs, 15 s) arrives at
    # 25 s, when H's reservation is node 0 at 31 s, so C would delay H and waits. At 31 s
    # J1 outlives its estimate, which doubles to 60 s: no event happens then, but at the
    # checkpoint end at 42 s the reservation is 62 s and C, ending at 57 s, backfills.
    power = replace(DEFAULT_POWER, drain_empty_nodes=False)
    jobs = (
        replace(
            job(1, "A", service_ms=100_000, gpus=4, interval_ms=20_000, stall_ms=1_000),
            scheduler_estimate_ms=30_000,
        ),
        replace(job(2, "A", submit_ms=1, service_ms=10_000, gpus=8), scheduler_estimate_ms=10_000),
        replace(
            job(3, "A", submit_ms=25_000, service_ms=15_000, gpus=2),
            scheduler_estimate_ms=15_000,
        ),
    )
    scenario = replace(inputs(jobs, {"A": (0,)}, power=power), dispatch="easy")
    sim = create_sim(scenario, Scripted())
    run_until(sim, 50_000)
    check(sim)
    assert observe_jobs(sim)[2].first_start_ms == 42_000
    assert _rejected(sim) == [1, 21_000, 25_000, 42_000]
