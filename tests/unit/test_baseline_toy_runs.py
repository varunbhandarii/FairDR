"""The baselines driving the engine on the toy instances.

Expected values are the hand-derived Toy 1 and Toy 2 answers and baseline hand-runs,
never output of the code under test.
"""

from dataclasses import replace
from decimal import Decimal
from typing import Any

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs, Sim, create_sim, observe_jobs, records, run_until
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import CapViolation, JobState, NodeSpec, PowerModelSpec
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import (
    AstraeaStyle,
    FixedPriority,
    HyPPCumulativeWatts,
    PerEventProportional,
    RoundRobinBurden,
    TenantTier,
    ThroughputGreedy,
)
from fairdr.policies.fairdr import FairDR

MINUTE = 60_000
CONFIG = FairDRConfig(eta=Decimal(0))
TOY_POWER = PowerModelSpec(300, 30, 30, 0, 0, 0, False)
SEED_0_TIERS = (TenantTier("A", 2), TenantTier("B", 0))


def _job(
    job_id: int, tenant: str, gpus: int, service_min: int, stall: int, restore: int
) -> JobSpec:
    service = service_min * MINUTE
    return JobSpec(job_id, tenant, "u", 0, service, service, gpus, 1, None, stall, restore, 800, 0)


def toy1(target_w: int = 2_688) -> EngineInputs:
    jobs = tuple(
        _job(job_id, tenant, gpus, service, MINUTE, 2 * MINUTE)
        for job_id, tenant, gpus, service in (
            (1, "A", 4, 120),
            (2, "A", 4, 60),
            (3, "B", 8, 180),
            (4, "B", 8, 30),
        )
    )
    return EngineInputs(
        jobs,
        (TenantSpec("A", 8, (0,)), TenantSpec("B", 8, (1,))),
        (NodeSpec(0, "A", 8), NodeSpec(1, "B", 8)),
        TOY_POWER,
        (CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, target_w),),
        0,
        1_000 * MINUTE,
    )


def toy2() -> EngineInputs:
    events = tuple(
        CurtailmentEvent(event_id, (n - 10) * MINUTE, n * MINUTE, (n + 60) * MINUTE, 4_080)
        for event_id, n in ((1, 60), (2, 180), (3, 300))
    )
    return EngineInputs(
        (_job(1, "A", 16, 600, 0, 0), _job(2, "B", 8, 1_000, 0, 0)),
        (TenantSpec("A", 16, (0, 1)), TenantSpec("B", 8, (2,))),
        (NodeSpec(0, "A", 8), NodeSpec(1, "A", 8), NodeSpec(2, "B", 8)),
        TOY_POWER,
        events,
        0,
        1_200 * MINUTE,
    )


def _run(inputs: EngineInputs, policy: CurtailmentPolicy[Any]) -> Sim:
    sim = create_sim(inputs, policy)
    return run_until(sim, inputs.horizon_ms)


def _finishes(sim: Sim) -> dict[int, int | None]:
    return {
        job.job_id: None if job.finish_ms is None else job.finish_ms // MINUTE
        for job in observe_jobs(sim)
    }


def _episodes(sim: Sim) -> list[tuple[int, str, int, int, int]]:
    """Charge slices merged into contiguous episodes per (job, kind, cause), in minutes."""
    merged: list[tuple[int, str, int, int, int]] = []
    for charge in sorted(
        records(sim).charges,
        key=lambda c: (c.job_id, c.kind, c.cause_event_id, c.interval_start_ms),
    ):
        if charge.kind == "rollback" or charge.duration_ms == 0:
            continue
        key = (charge.job_id, charge.kind, charge.cause_event_id)
        if merged and merged[-1][:3] == key and merged[-1][4] == charge.interval_start_ms:
            merged[-1] = (*key, merged[-1][3], charge.interval_end_ms)
        else:
            merged.append((*key, charge.interval_start_ms, charge.interval_end_ms))
    return [
        (job, kind, cause, start // MINUTE, end // MINUTE)
        for job, kind, cause, start, end in merged
    ]


def _trajectory(sim: Sim) -> tuple[object, ...]:
    log = records(sim)
    return (log.transitions, log.charges, log.violations, observe_jobs(sim))


def test_toy1_throughput_greedy_matches_the_oracle_and_fairdr_at_eta_zero() -> None:
    greedy = _run(toy1(), ThroughputGreedy(CONFIG))
    assert _finishes(greedy) == {1: 120, 2: 60, 3: 243, 4: 273}
    assert _episodes(greedy) == [
        (3, "pause", 1, 50, 110),
        (3, "restore", 1, 110, 112),
        (3, "signal_checkpoint", 1, 49, 50),
        (4, "defer", 1, 50, 110),
    ]
    assert records(greedy).violations == ()
    assert _trajectory(greedy) == _trajectory(_run(toy1(), FairDR(CONFIG)))


def test_toy2_throughput_greedy_pauses_a_every_event_like_fairdr_at_eta_zero() -> None:
    greedy = _run(toy2(), ThroughputGreedy(CONFIG))
    assert _finishes(greedy) == {1: 780, 2: 1_000}
    assert _episodes(greedy) == [
        (1, "pause", 1, 60, 120),
        (1, "pause", 2, 180, 240),
        (1, "pause", 3, 300, 360),
    ]
    assert _trajectory(greedy) == _trajectory(_run(toy2(), FairDR(CONFIG)))


def test_fixed_priority_seed_0_sheds_tenant_b_on_both_toys() -> None:
    first = _run(toy1(), FixedPriority(SEED_0_TIERS))
    assert _finishes(first) == {1: 120, 2: 60, 3: 243, 4: 273}
    second = _run(toy2(), FixedPriority(SEED_0_TIERS))
    assert _finishes(second) == {1: 600, 2: 1_180}
    assert _episodes(second) == [
        (2, "pause", 1, 60, 120),
        (2, "pause", 2, 180, 240),
        (2, "pause", 3, 300, 360),
    ]
    assert records(second).violations == ()


def test_toy1_per_event_proportional_holds_j1_and_j3_for_the_event() -> None:
    # Baseline specification section 9.2: J4 runs once J2 finishes at 60; the held
    # victims restore together at CAP_END.
    sim = _run(toy1(), PerEventProportional(CONFIG))
    assert _finishes(sim) == {1: 183, 2: 60, 3: 243, 4: 90}
    assert _episodes(sim) == [
        (1, "pause", 1, 50, 110),
        (1, "restore", 1, 110, 112),
        (1, "signal_checkpoint", 1, 49, 50),
        (3, "pause", 1, 50, 110),
        (3, "restore", 1, 110, 112),
        (3, "signal_checkpoint", 1, 49, 50),
        (4, "defer", 1, 50, 60),
    ]
    assert records(sim).violations == ()


def test_toy2_per_event_proportional_pauses_a_every_event() -> None:
    sim = _run(toy2(), PerEventProportional(CONFIG))
    assert _finishes(sim) == {1: 780, 2: 1_000}
    assert _episodes(sim) == [
        (1, "pause", 1, 60, 120),
        (1, "pause", 2, 180, 240),
        (1, "pause", 3, 300, 360),
    ]
    assert records(sim).violations == ()


def test_toy1_hypp_follows_the_alternative_plan() -> None:
    # Baseline specification section 9.2: the oracle's alternative plan {J1, J2}.
    sim = _run(toy1(), HyPPCumulativeWatts(CONFIG))
    assert _finishes(sim) == {1: 183, 2: 123, 3: 180, 4: 210}
    assert records(sim).violations == ()
    assert {episode[0] for episode in _episodes(sim) if episode[1] == "pause"} == {1, 2}


def test_toy2_hypp_alternates_a_b_a() -> None:
    sim = _run(toy2(), HyPPCumulativeWatts(CONFIG))
    assert _finishes(sim) == {1: 720, 2: 1_060}
    assert _episodes(sim) == [
        (1, "pause", 1, 60, 120),
        (1, "pause", 3, 300, 360),
        (2, "pause", 2, 180, 240),
    ]
    assert records(sim).violations == ()


def test_toy1_astraea_style_follows_the_throughput_timeline() -> None:
    sim = _run(toy1(), AstraeaStyle())
    assert _finishes(sim) == {1: 120, 2: 60, 3: 243, 4: 273}
    assert _trajectory(sim) == _trajectory(_run(toy1(), ThroughputGreedy(CONFIG)))


def test_toy2_astraea_style_alternates_a_b_a() -> None:
    sim = _run(toy2(), AstraeaStyle())
    assert _finishes(sim) == {1: 720, 2: 1_060}
    assert _episodes(sim) == [
        (1, "pause", 1, 60, 120),
        (1, "pause", 3, 300, 360),
        (2, "pause", 2, 180, 240),
    ]
    assert records(sim).violations == ()


def test_toy1_round_robin_follows_the_throughput_timeline() -> None:
    sim = _run(toy1(), RoundRobinBurden())
    assert _finishes(sim) == {1: 120, 2: 60, 3: 243, 4: 273}
    assert _trajectory(sim) == _trajectory(_run(toy1(), ThroughputGreedy(CONFIG)))


def test_toy2_round_robin_alternates_a_b_a() -> None:
    sim = _run(toy2(), RoundRobinBurden())
    assert _finishes(sim) == {1: 720, 2: 1_060}
    assert _episodes(sim) == [
        (1, "pause", 1, 60, 120),
        (1, "pause", 3, 300, 360),
        (2, "pause", 2, 180, 240),
    ]
    assert records(sim).violations == ()


def test_infeasible_cap_pauses_every_running_job_and_logs_one_violation() -> None:
    for policy in (
        ThroughputGreedy(CONFIG),
        FixedPriority(SEED_0_TIERS),
        PerEventProportional(CONFIG),
        HyPPCumulativeWatts(CONFIG),
        AstraeaStyle(),
        RoundRobinBurden(),
    ):
        sim = create_sim(toy1(target_w=0), policy)
        run_until(sim, 51 * MINUTE)
        states = {job.job_id: job.state for job in observe_jobs(sim)}
        assert states == {
            1: JobState.PAUSED,
            2: JobState.PAUSED,
            3: JobState.PAUSED,
            4: JobState.DEFERRED,
        }
        run_until(sim, sim.inputs.horizon_ms)
        # Sixteen idle GPUs draw 480 W against a 0 W target for the whole event.
        assert [replace(violation, record_id=0) for violation in records(sim).violations] == [
            CapViolation(0, 1, 50 * MINUTE, 110 * MINUTE, 0, 480, 480, 480 * 60 * MINUTE)
        ]
