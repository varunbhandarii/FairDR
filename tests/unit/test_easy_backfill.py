"""Hand-solved EASY backfill toys. Defaults: 8-GPU nodes, host 560 W, bare idle 30 W,
active 240 W per GPU (an occupied slot adds 210 W), draining off unless stated; every
job's service equals its scheduler estimate so the reservations come out exact."""

from dataclasses import replace
from pathlib import Path

from fairdr.core.engine import EngineInputs, create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import TransitionReason
from fairdr.policies.backfill import SCHEDULER_LIMIT_MS, corrected_estimate
from fairdr.workload.estimates import LIMIT_MS
from tests.fixtures.engine_cases import DEFAULT_POWER, Scripted, inputs, job

POWER = replace(DEFAULT_POWER, drain_empty_nodes=False)


def _job(job_id: int, gpus: int, service_ms: int, submit_ms: int = 0) -> JobSpec:
    spec = job(job_id, "A", submit_ms=submit_ms, service_ms=service_ms, gpus=gpus)
    return replace(spec, scheduler_estimate_ms=service_ms)


def _starts(scenario: EngineInputs, dispatch: str, until_ms: int) -> dict[int, int | None]:
    sim = create_sim(replace(scenario, dispatch=dispatch), Scripted())
    run_until(sim, until_ms)
    check(sim)
    return {obs.job_id: obs.first_start_ms for obs in observe_jobs(sim)}


# J1 (4 GPUs) and J2 (8 GPUs) fill nodes 0 and 1 except four slots of node 0. The head H
# (8 GPUs, from 1 s) can start only when J1 ends at 100 s on node 0: that is its
# reservation. J4 (2 GPUs, 50 s) fits node 0 now and ends by 100 s, so it backfills;
# J5 (2 GPUs, 150 s) would hold node 0 past 100 s and must wait until H (100-150 s) ends.
SHORT_AND_LONG = inputs(
    (
        _job(1, 4, 100_000),
        _job(2, 8, 200_000),
        _job(3, 8, 50_000, submit_ms=1_000),
        _job(4, 2, 50_000, submit_ms=2_000),
        _job(5, 2, 150_000, submit_ms=3_000),
    ),
    {"A": (0, 1)},
    power=POWER,
    horizon_ms=1_000_000,
)


def test_a_short_job_backfills_and_a_long_one_waits_for_the_reservation() -> None:
    assert _starts(SHORT_AND_LONG, "easy", 400_000) == {
        1: 0,
        2: 0,
        3: 100_000,
        4: 2_000,
        5: 150_000,
    }
    # Strict FIFO: everything behind H waits for H to end on node 0.
    assert _starts(SHORT_AND_LONG, "fifo", 400_000) == {
        1: 0,
        2: 0,
        3: 100_000,
        4: 150_000,
        5: 150_000,
    }


def test_a_reservation_across_two_nodes() -> None:
    # H needs two whole nodes: node 0 frees at 100 s and node 2 at 150 s (J3), so it
    # reserves nodes 0 and 2 from 150 s. J5 (4 GPUs, 100 s) fits node 2 now and ends at
    # 102 s: it backfills. J6 (4 GPUs, 200 s) would hold node 0 or 2 past 150 s: it waits
    # until H (150-200 s) ends.
    scenario = inputs(
        (
            _job(1, 8, 100_000),
            _job(2, 8, 300_000),
            _job(3, 4, 150_000),
            _job(4, 16, 50_000, submit_ms=1_000),
            _job(5, 4, 100_000, submit_ms=2_000),
            _job(6, 4, 200_000, submit_ms=3_000),
        ),
        {"A": (0, 1, 2)},
        power=POWER,
        horizon_ms=1_000_000,
    )
    assert _starts(scenario, "easy", 600_000) == {
        1: 0,
        2: 0,
        3: 0,
        4: 150_000,
        5: 2_000,
        6: 200_000,
    }


def test_backfill_under_an_announced_cap_and_a_deferred_head_blocking_it() -> None:
    # The cap is announced at 1.5 s (active 60-400 s, 4,500 W). Running draw is 1,640 W on
    # node 0 and 2,480 W on node 1. J4 (2 GPUs) would raise the projection to 4,540 W and
    # is refused; J5 (1 GPU, 30 s) reaches 4,330 W and backfills. At 100 s H fits node 0
    # but 3,280 + 1,680 = 4,960 W fails the active cap: H is cap-deferred, and while it is,
    # its tenant does not backfill, although J4 would fit node 0 at 3,700 W. When J2 ends
    # at 200 s, H fits (3,280 W) and starts, and J4 follows on node 1 (3,700 W).
    scenario = inputs(
        (
            _job(1, 4, 100_000),
            _job(2, 8, 200_000),
            _job(3, 8, 50_000, submit_ms=1_000),
            _job(4, 2, 50_000, submit_ms=2_000),
            _job(5, 1, 30_000, submit_ms=3_000),
        ),
        {"A": (0, 1)},
        events=(CurtailmentEvent(1, 1_500, 60_000, 400_000, 4_500),),
        power=POWER,
        horizon_ms=1_000_000,
    )
    sim = create_sim(replace(scenario, dispatch="easy"), Scripted())
    run_until(sim, 500_000)
    check(sim)
    starts = {obs.job_id: obs.first_start_ms for obs in observe_jobs(sim)}
    assert starts == {1: 0, 2: 0, 3: 200_000, 4: 200_000, 5: 3_000}
    deferred = [
        (record.time_ms, record.reason)
        for record in records(sim).transitions
        if record.job_id == 3 and record.state_after is not None
    ]
    assert (100_000, TransitionReason.CAP_DEFERRED) in deferred
    assert records(sim).violations == ()


def test_fifo_dispatch_is_the_default_and_never_backfills() -> None:
    assert SHORT_AND_LONG.dispatch == "fifo"
    assert _starts(SHORT_AND_LONG, "fifo", 400_000)[4] == 150_000


def test_backfill_uses_the_scheduler_estimate_never_the_true_service() -> None:
    # J4 would truly end at 52 s, before H's 100 s reservation, but its estimate says 152 s;
    # without an estimate a job counts the 14-day limit. Neither backfills.
    for estimate in (150_000, None):
        jobs = tuple(
            replace(spec, scheduler_estimate_ms=estimate) if spec.job_id == 4 else spec
            for spec in SHORT_AND_LONG.jobs
        )
        assert _starts(replace(SHORT_AND_LONG, jobs=jobs), "easy", 400_000)[4] == 150_000


def test_fifo_runs_and_configurations_keep_their_identity() -> None:
    from fairdr.config import load_config
    from fairdr.experiments.identity import canonical_config

    config = load_config(Path("configs/scenarios/venus_top5_2day.yaml"))
    assert config.engine.dispatch == "fifo"
    assert b"dispatch" not in canonical_config(config)
    easy = config.model_copy(
        update={"engine": config.engine.model_copy(update={"dispatch": "easy"})}
    )
    assert b'"dispatch":"easy"' in canonical_config(easy)


def test_an_outlived_estimate_doubles_up_to_the_limit() -> None:
    assert SCHEDULER_LIMIT_MS == LIMIT_MS
    assert corrected_estimate(50_000, 10_000) == 50_000
    assert corrected_estimate(50_000, 50_000) == 100_000
    assert corrected_estimate(50_000, 60_000) == 100_000
    assert corrected_estimate(1, 1_000) == 1_024
    assert corrected_estimate(1, 1_000_000_000) == 1 << 30
    assert corrected_estimate(1, 1_100_000_000) == SCHEDULER_LIMIT_MS
    # Past the limit the job is expected to end now.
    assert corrected_estimate(SCHEDULER_LIMIT_MS, SCHEDULER_LIMIT_MS + 5) == (
        SCHEDULER_LIMIT_MS + 5
    )


def test_a_reservation_uses_the_corrected_estimate_of_an_overdue_job() -> None:
    # J1 (4 GPUs on node 0) is estimated at 50 s but runs 100 s. From 60 s its estimate is
    # 100 s, so H's reservation is node 0 at 100 s: C1 (2 GPUs, 30 s) ends by then and
    # backfills at 60 s; C2 (2 GPUs, 50 s) would not and waits for H (100-150 s). Read as
    # ending now, J1 would forbid C1; read at the 14-day limit, H would reserve node 1 at
    # 200 s instead and C2 would backfill on node 0.
    jobs = (
        replace(_job(1, 4, 100_000), scheduler_estimate_ms=50_000),
        _job(2, 8, 200_000),
        _job(3, 8, 50_000, submit_ms=1_000),
        _job(4, 2, 30_000, submit_ms=60_000),
        _job(5, 2, 50_000, submit_ms=61_000),
    )
    scenario = inputs(jobs, {"A": (0, 1)}, power=POWER, horizon_ms=1_000_000)
    assert _starts(scenario, "easy", 400_000) == {
        1: 0,
        2: 0,
        3: 100_000,
        4: 60_000,
        5: 150_000,
    }


def test_a_job_on_the_reserved_nodes_ends_before_the_head_must_wake_the_rest() -> None:
    # Draining on. A cap (10-100 s, 2,000 W) drains nodes 1 and 2; they stay OFF after it.
    # J (4 GPUs) holds node 0 until 400 s. H (24 GPUs) arrives at 200 s: it needs node 0
    # whole and both OFF nodes, so it cannot request a wake yet and is blocked for
    # resources, with T = 500 s (OFF nodes free from 200 + 300 s) on N = {0, 1, 2}. It
    # wakes the OFF nodes only once node 0 is free, so a job on node 0 must end by
    # T - wake = 200 s. C (4 GPUs, 250 s, at 210 s) would end at 460 s, by T: it used to
    # backfill, kept H from waking the nodes until 460 s and delayed it to 760 s. It is
    # refused: H wakes them when J ends at 400 s and starts at 700 s; C follows when H ends.
    scenario = inputs(
        (
            _job(1, 4, 400_000),
            _job(2, 24, 60_000, submit_ms=200_000),
            _job(3, 4, 250_000, submit_ms=210_000),
        ),
        {"A": (0, 1, 2)},
        events=(CurtailmentEvent(1, 0, 10_000, 100_000, 2_000),),
        horizon_ms=5_000_000,
    )
    assert scenario.power.drain_empty_nodes
    assert _starts(scenario, "easy", 5_000_000) == {1: 0, 2: 700_000, 3: 760_000}
