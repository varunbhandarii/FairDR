"""Each baseline behaves as its source paper describes, on engine-driven micro-scenarios.

Every expected value is derived by hand before the code runs; the derivations are in the
comments and in the baseline research notes. Scenarios use ``tests.fixtures.micro``:
pausing a g-GPU job frees 210 * g W, so each pick's relief and every HyPP key is exact.
HyPP keys are committed W·min per quota GPU; commitments are stored in W·ms.
"""

from decimal import Decimal

import pytest

from fairdr.config import FairDRConfig
from fairdr.policies.baselines import (
    AstraeaStyle,
    HyPPCumulativeWatts,
    HyPPState,
    PerEventProportional,
    RoundRobinBurden,
    TenantWattTime,
    ThemisStyle,
    ThroughputGreedy,
)
from fairdr.workload.attributes import event_tenant_orders
from tests.fixtures.micro import MINUTE, a1, a2, c1, c3, h1, h2, h3, run, th1, ti1, victims

CONFIG = FairDRConfig(eta=Decimal(0))


def committed_w_min(state: HyPPState) -> dict[str, int]:
    """Commitments in W·min, checked to be whole minutes."""
    result: dict[str, int] = {}
    for row in state.watt_time:
        assert row.committed_w_ms % MINUTE == 0
        result[row.tenant] = row.committed_w_ms // MINUTE
    return result


# HyPP (Sun, Ren, Wu, IEEE TCC 8(1), Eq. 8 and Alg. 3): the tenant whose cumulative
# reduction per budget stays smallest sheds next. Every pick below frees 1,680 W.


def test_h1_hypp_currency_is_watt_time_not_event_count() -> None:
    # Keys per quota GPU after the pick, in W·min:
    # E1 (H 120): A 201,600/8 = 25,200 = B 25,200, tie to A.
    # E2 to E5 (H 30): A (201,600 + 50,400)/8 = 31,500 against B 6,300, 12,600, 18,900
    # and 25,200, so B sheds four times. E6: A 31,500 = B 252,000/8 = 31,500, tie to A.
    outcome = run(h1(), HyPPCumulativeWatts(CONFIG))
    assert victims(outcome) == [[1], [2], [2], [2], [2], [1]]
    assert committed_w_min(outcome.state) == {"A": 252_000, "B": 201_600}


def test_h1_round_robin_counts_events_and_throughput_greedy_never_switches() -> None:
    # Round-robin alternates A, B, A, B, A, B whatever the durations. Throughput-greedy
    # ranks J1 above J2 at every notice: 1,680 / (H/3,000) > 1,680 / (H/2,000).
    assert victims(run(h1(), RoundRobinBurden())) == [[1], [2], [1], [2], [1], [2]]
    assert victims(run(h1(), ThroughputGreedy(CONFIG))) == [[1]] * 6


def test_h2_hypp_long_run_shares_follow_quota() -> None:
    # A has quota 16, B quota 8; each pick commits 1,680 * 60 = 100,800 W·min.
    # E1: A 6,300 < B 12,600. E2: A 12,600 = B 12,600, tie to A. E3: A 18,900 > B 12,600.
    # E4: A 18,900 < B 25,200. E5: A 25,200 = B 25,200, tie to A. E6: A 31,500 > B 25,200.
    # A's greedy-rank maximum is always J1 (service 5,000 over J3's 4,000).
    outcome = run(h2(), HyPPCumulativeWatts(CONFIG))
    assert victims(outcome) == [[1], [1], [2], [1], [1], [2]]
    commitments = committed_w_min(outcome.state)
    assert commitments == {"A": 403_200, "B": 201_600}
    assert commitments["A"] // 16 == commitments["B"] // 8 == 25_200


def test_h2_round_robin_ignores_quota() -> None:
    # One turn each; within A, equal relief goes to the lower job ID, J1.
    assert victims(run(h2(), RoundRobinBurden())) == [[1], [2], [1], [2], [1], [2]]


def test_h3_hypp_water_fills_within_an_event_and_corrects_across_events() -> None:
    # Each 2-GPU pick commits 420 * 60 = 25,200 W·min; keys are per 8 quota GPUs.
    # E1: A 3,150 = B 3,150 -> A (J1); A 6,300 > B 3,150 -> B (J5); 6,300 = 6,300 -> A (J2).
    # E2 from A 50,400, B 25,200: A 9,450 > B 6,300 -> B (J5); 9,450 = 9,450 -> A (J1);
    # A 12,600 > B 9,450 -> B (J6). Both tenants end at 75,600 W·min.
    outcome = run(h3(), HyPPCumulativeWatts(CONFIG))
    assert outcome.picks == {1: [1, 5, 2], 2: [5, 1, 6]}
    assert victims(outcome) == [[1, 2, 5], [1, 5, 6]]
    assert outcome.state.watt_time == (
        TenantWattTime("A", 8, 75_600 * MINUTE),
        TenantWattTime("B", 8, 75_600 * MINUTE),
    )


# Carbon Responder CR2 (arXiv 2311.08589, Eq. 4) as adapted: each event's need is split by
# current draw (HyPP's PropR2), with no memory across events. C1 needs R = 1,680 W.


def test_c1_proportional_splits_by_draw_not_quota() -> None:
    # Draws: A 16 * 240 = 3,840 W, B 8 * 240 = 1,920 W; shares 1,120 and 560 W.
    # A, the larger draw, goes first: J1, J2, J3 free 1,260 >= 1,120, carry 140.
    # B owes 560 - 140 = 420: J9 frees exactly 420. The projection reaches 4,320 = target.
    outcome = run(c1(), PerEventProportional(CONFIG))
    assert victims(outcome) == [[1, 2, 3, 9]]


def test_c1_hypp_water_fills_by_quota_instead() -> None:
    # Equal quotas of 16: picks alternate A (tie), B, A (tie), B; 2 jobs each.
    outcome = run(c1(), HyPPCumulativeWatts(CONFIG))
    assert outcome.picks == {1: [1, 9, 2, 10]}


def test_c2_proportional_repeats_its_split_regardless_of_the_first_event() -> None:
    # Nothing carries over: at E2 every job runs again and the split is C1's.
    outcome = run(c1(events=2), PerEventProportional(CONFIG))
    assert victims(outcome) == [[1, 2, 3, 9], [1, 2, 3, 9]]


def test_c3_byte_order_ties_put_every_equal_draw_event_on_the_same_tenant() -> None:
    # Regression record of the byte-order tie (no seeded orders): equal draws of 1,920 W,
    # shares 420 W each. A goes first and its single gang frees 1,680 W; the carry of 1,260
    # covers B. Every event lands on A, an artifact of indivisible gangs and a fixed tie
    # order, not of memorylessness.
    outcome = run(c3(), PerEventProportional(CONFIG))
    assert victims(outcome) == [[1], [1], [1]]


@pytest.mark.parametrize(
    ("root_seed", "expected"),
    [
        # Keys from tests/unit/test_rng.py (stream baseline.event_tenant_order, entity the
        # tenant, draw index the event ID); the smaller key goes first. Seed 0: E1 A 0x0218
        # < B 0x0a98; E2 B 0x5753 < A 0x7e67; E3 B 0x53a8 < A 0x6904. Seed 1: E1 B 0x6dad
        # < A 0x8e94; E2 A 0xe363 < B 0xf089; E3 A 0x9720 < B 0xfa7b.
        (0, [[1], [2], [2]]),
        (1, [[2], [1], [1]]),
    ],
)
def test_c3_seeded_orders_put_each_event_on_its_first_ordered_tenant(
    root_seed: int, expected: list[list[int]]
) -> None:
    inputs = c3()
    orders = event_tenant_orders(root_seed, ("A", "B"), (e.event_id for e in inputs.events))
    outcome = run(inputs, PerEventProportional(CONFIG, orders))
    assert victims(outcome) == expected


def test_c3_hypp_alternates_on_the_same_instance() -> None:
    # E1 tie to A; E2 A 25,200 > B 12,600; E3 tie to A.
    assert victims(run(c3(), HyPPCumulativeWatts(CONFIG))) == [[1], [2], [1]]


# Astraea (Ye et al., TPDS 33(11), Eq. 12 with the Eq. 16 quota share; Alg. 1 Phase 1):
# the most-served tenant, by attained GPU time per quota projected to the event's end, sheds.


def test_a1_most_served_tenant_sheds_again_although_it_bore_the_last_event() -> None:
    # E0 (30 to 90): only J1 runs; every policy pauses it. At E1's notice (150, end 220):
    # A_A = 8 * (30 + 60) = 720 GPU-min, A_B = 8 * 50 = 400.
    # rho_A = (720 + 8 * 70) / (8 * 220) = 8/11 > rho_B = (400 + 560) / 1,760 = 6/11.
    assert victims(run(a1(), AstraeaStyle())) == [[1], [1]]


def test_a1_burden_currencies_switch_to_b_instead() -> None:
    # HyPP: A committed 1,680 * 60 = 100,800 W·min, so A 25,200 > B 12,600.
    # Throughput-greedy: J2's rank 1,680 / (60/1,500) beats J1's 1,680 / (60/1,000).
    # Round-robin: E0 was A's turn, E1 is B's.
    for policy in (HyPPCumulativeWatts(CONFIG), ThroughputGreedy(CONFIG), RoundRobinBurden()):
        assert victims(run(a1(), policy)) == [[1], [2]], policy.name


def test_a2_within_the_tenant_the_job_with_most_attained_service_yields() -> None:
    # Tiresias's continuous 2D-LAS key (Pseudocode 1, line 3): J1 1 * 150 = 150 GPU-min,
    # J3 4 * 50 = 200 GPU-min, so J3 yields although J1 alone would cover the 210 W.
    # Astraea's own job fairness (Eq. 15, Alg. 2) would pick J1: it ran its whole life
    # (rho_job 1) while J3 queued for 100 of its 150 minutes (rho_job below one half).
    # The baseline keeps Tiresias's order and is labeled "Astraea tenant order with
    # Tiresias job order": the view cannot supply the fair-share history Eq. 15 needs.
    outcome = run(a2(), AstraeaStyle())
    assert victims(outcome) == [[3]]


def test_ti1_continuous_las_sheds_the_most_attained_gang_until_attainment_crosses() -> None:
    # Equal quotas and one gang each, so Astraea-style's tenant ratio orders tenants by
    # attained service, which is continuous 2D-LAS. Attained GPU-min at the notices
    # (J1, J2): 2,320/720, 3,440/2,320, 4,560/3,920, 5,680/5,520, then 6,800/7,120.
    # Discretized Tiresias would put both in its second queue and preempt the later start,
    # J2, at every event.
    assert victims(run(ti1(), AstraeaStyle())) == [[1], [1], [1], [1], [2]]


# Themis (Mahajan et al., NSDI 2020, section 3.2 and Pseudocode 1), tenant level: shed where
# the projected finish-time ratio T_sh / T_id stays smallest, min-max over tenants.


def test_th1_themis_style_pauses_the_job_whose_ratio_rises_least_even_twice() -> None:
    # One gang per tenant, so T_id is the predicted service (N = 1, 8 GPUs of quota 8).
    # E0 (notice 50): pausing J1 gives A 3,060/3,000 = 1.02, pausing J2 gives B 660/600 =
    # 1.1; max 1.02 < 1.1. E1 (notice 170): A is at 3,060/3,000 = 1.02; pausing J1 gives
    # 1.04, pausing J2 gives 1.1. With two tenants floor(0.2 * 2) = 0 are protected.
    assert victims(run(th1(), ThemisStyle(CONFIG))) == [[1], [1]]


def test_th1_burden_and_attainment_currencies_switch_to_b() -> None:
    # HyPP: A 25,200 > B 12,600 W·min per GPU. Astraea-style: rho_A = (880 + 560) / 1,920
    # = 0.75 < rho_B = (1,360 + 560) / 1,920 = 1. Round-robin: B's turn.
    for policy in (HyPPCumulativeWatts(CONFIG), AstraeaStyle(), RoundRobinBurden()):
        assert victims(run(th1(), policy)) == [[1], [2]], policy.name
