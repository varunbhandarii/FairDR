"""The policies see EASY backfill as the engine applies it: the same reservation from a
view, and queue-aware pricing of the first job that would backfill."""

from dataclasses import replace

from fairdr.core.engine import _head_reservation, _view, create_sim, observe_jobs, run_until
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.policies.backfill import earliest_start, easy_reservation, fit_nodes
from fairdr.policies.common import _blocked_head
from tests.fixtures.engine_cases import DEFAULT_POWER, Scripted, inputs, job

POWER = replace(DEFAULT_POWER, drain_empty_nodes=False)


def _job(job_id: int, gpus: int, service_ms: int, submit_ms: int = 0) -> JobSpec:
    spec = job(job_id, "A", submit_ms=submit_ms, service_ms=service_ms, gpus=gpus)
    return replace(spec, scheduler_estimate_ms=service_ms)


def test_fit_and_earliest_start_follow_the_placement_rule() -> None:
    assert fit_nodes({0: 8, 1: 3, 2: 4}, 3, 8) == frozenset({1})
    assert fit_nodes({0: 8, 1: 8, 2: 4}, 12, 8) == frozenset({0, 2})
    assert fit_nodes({0: 7, 1: 8}, 16, 8) is None
    releases = [(100, 0, 1), (150, 2, 4)]
    assert earliest_start({0: 7, 1: 0, 2: 4}, releases, 10, 16, 8) == (150, frozenset({0, 2}))


def test_the_view_reservation_equals_the_engine_reservation() -> None:
    # Two nodes: J1 (4 GPUs, 100 s) and J2 (8 GPUs, 200 s) are running; H (8 GPUs) waits.
    scenario = inputs(
        (_job(1, 4, 100_000), _job(2, 8, 200_000), _job(3, 8, 50_000, submit_ms=1_000)),
        {"A": (0, 1)},
        power=POWER,
    )
    sim = create_sim(replace(scenario, dispatch="easy"), Scripted())
    run_until(sim, 40_001)
    assert _head_reservation(sim, 2) == (100_000, frozenset({0}))
    assert easy_reservation(_view(sim), 3) == (100_000, frozenset({0}))
    # With J1 taken as paused now, H could start at once on node 0.
    assert easy_reservation(_view(sim), 3, (1,)) == (40_001, frozenset({0}))


def test_the_view_reservation_corrects_an_overdue_estimate() -> None:
    # J1 (4 GPUs) is estimated at 50 s but runs 100 s, so from 50 s its estimate doubles to
    # 100 s: at 55 s both reservations place H on node 0 at 100 s, not at once.
    scenario = inputs(
        (
            replace(_job(1, 4, 100_000), scheduler_estimate_ms=50_000),
            _job(2, 8, 200_000),
            _job(3, 8, 50_000, submit_ms=1_000),
        ),
        {"A": (0, 1)},
        power=POWER,
    )
    sim = create_sim(replace(scenario, dispatch="easy"), Scripted())
    run_until(sim, 55_000)
    assert _head_reservation(sim, 2) == (100_000, frozenset({0}))
    assert easy_reservation(_view(sim), 3) == (100_000, frozenset({0}))


def test_queue_aware_pricing_sees_the_job_that_would_backfill() -> None:
    # J1 (6 GPUs) and S (1 GPU, 300 s) share node 0, J2 fills node 1; H (8 GPUs) waits. Under
    # an announced 4,700 W cap C (1 GPU, 10 s) fits node 0 but 4,750 + 210 W fails, so it
    # waits too. Pausing S frees no gang for H, but H's reservation moves to node 0 at
    # 100 s, before which C would end: C is the job a pause of S would have to unblock,
    # and its admission (4,750 W) still fails the cap.
    scenario = inputs(
        (
            _job(1, 6, 100_000),
            _job(2, 8, 200_000),
            _job(3, 1, 300_000),
            _job(4, 8, 50_000, submit_ms=1_000),
            _job(5, 1, 10_000, submit_ms=3_000),
        ),
        {"A": (0, 1)},
        events=(CurtailmentEvent(1, 2_000, 60_000, 90_000, 4_700),),
        power=POWER,
    )
    for dispatch, expected in (("easy", 5), ("fifo", None)):
        sim = create_sim(replace(scenario, dispatch=dispatch), Scripted())
        run_until(sim, 3_001)
        assert observe_jobs(sim)[4].first_start_ms is None
        view = _view(sim)
        small = next(entry for entry in view.jobs if entry.job_id == 3)
        blocked = _blocked_head(small, view, 60_000)
        assert (None if blocked is None else blocked.job_id) == expected
