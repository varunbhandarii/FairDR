from fractions import Fraction

from fairdr.metrics.feasibility import (
    SeedResult,
    decide,
    leave_one_out,
    repeat_victim,
    spread_ratio,
)

FIVE: tuple[str, ...] = ("vcJsw", "vcKeu", "vcYVn", "vcefl", "vcvGl")


def _seed(
    seed: int, ratio: Fraction | None, *, m1: Fraction = Fraction(1), valid: bool = True
) -> SeedResult:
    zero = dict.fromkeys(FIVE, Fraction(0))
    return SeedResult(
        seed=seed,
        policy="throughput-greedy",
        valid=valid,
        tenant_slowdown=zero,
        direct_per_quota_ms=zero,
        direct_by_event={},
        attributed_gpu_per_quota_ms=zero,
        exposure_jobs=dict.fromkeys(FIVE, 0),
        exposure_gpu_hours=zero,
        ratio=ratio,
        direct_ratio=None,
        gini=Fraction(0),
        theil=0.0,
        repeat_victim=None,
        leave_one_out=dict.fromkeys(FIVE),
        tau_ratios={60_000: None, 600_000: None},
        ratio_without_cancelled=None,
        worst_tenant="vcJsw",
        m1=m1,
        m2=Fraction(0),
        direct_share=dict.fromkeys(FIVE),
    )


def test_ratio_runs_from_one_to_the_tenant_count() -> None:
    assert spread_ratio(dict.fromkeys(FIVE, Fraction(1, 3))) == 1
    assert spread_ratio({**dict.fromkeys(FIVE, Fraction(0)), "vcJsw": Fraction(2)}) == 5
    assert spread_ratio(dict.fromkeys(FIVE, Fraction(0))) is None
    assert spread_ratio({"A": Fraction(-1), "B": Fraction(1)}) is None
    assert spread_ratio({"A": Fraction(0), "B": Fraction(49, 40)}) == 2


def test_leave_one_out_drops_each_tenant() -> None:
    values = {"A": Fraction(3), "B": Fraction(1), "C": Fraction(0)}
    assert leave_one_out(values) == {"A": 2, "B": Fraction(2), "C": Fraction(3, 2)}
    assert leave_one_out({"A": Fraction(1), "B": Fraction(0)}) == {"A": None, "B": 1}


def test_repeat_victim_needs_a_unique_nonzero_leader_in_both_events() -> None:
    same = {1: {"A": Fraction(2), "B": Fraction(1)}, 2: {"A": Fraction(5), "B": Fraction(0)}}
    assert repeat_victim(same) is True
    switched = {1: {"A": Fraction(2), "B": Fraction(1)}, 2: {"A": Fraction(0), "B": Fraction(1)}}
    assert repeat_victim(switched) is False
    tied = {1: {"A": Fraction(1), "B": Fraction(1)}, 2: {"A": Fraction(1), "B": Fraction(0)}}
    assert repeat_victim(tied) is None
    assert repeat_victim({1: {"A": Fraction(1)}}) is None
    assert repeat_victim({1: {"A": Fraction(0)}, 2: {"A": Fraction(1)}}) is None


def test_go_needs_both_lower_ends_above_the_threshold() -> None:
    decision = decide(
        [_seed(s, Fraction(2)) for s in range(30)], all_runs_valid=True, identity_passed=True
    )
    assert (decision.outcome, decision.mean_ratio, decision.lower) == ("GO", 2, 2.0)
    assert decision.t_interval is not None and decision.bootstrap_interval is not None
    assert not decision.concentrated_but_small


def test_weak_when_the_mean_clears_but_the_lower_end_does_not() -> None:
    ratios = [Fraction(1)] * 15 + [Fraction(23, 10)] * 15
    decision = decide(
        [_seed(s, r) for s, r in enumerate(ratios)], all_runs_valid=True, identity_passed=True
    )
    assert decision.mean_ratio == Fraction(165, 100)
    assert decision.lower is not None and decision.lower <= 1.5
    assert decision.outcome == "WEAK"


def test_no_go_at_or_below_the_threshold() -> None:
    ratios = [Fraction(1)] * 15 + [Fraction(2)] * 15
    decision = decide(
        [_seed(s, r) for s, r in enumerate(ratios)], all_runs_valid=True, identity_passed=True
    )
    assert (decision.mean_ratio, decision.outcome) == (Fraction(3, 2), "NO-GO")


def test_inconclusive_conditions() -> None:
    three_missing = [_seed(s, None if s < 3 else Fraction(2)) for s in range(30)]
    assert decide(three_missing, all_runs_valid=True, identity_passed=True).outcome == "GO"
    four_missing = [_seed(s, None if s < 4 else Fraction(2)) for s in range(30)]
    decision = decide(four_missing, all_runs_valid=True, identity_passed=True)
    assert (decision.outcome, decision.seeds_without_ratio) == ("INCONCLUSIVE", 4)
    seeds = [_seed(s, Fraction(2)) for s in range(30)]
    assert decide(seeds, all_runs_valid=False, identity_passed=True).outcome == "INCONCLUSIVE"
    assert decide(seeds, all_runs_valid=True, identity_passed=False).outcome == "INCONCLUSIVE"
    short = decide(seeds[:29], all_runs_valid=True, identity_passed=True)
    assert (short.outcome, short.reasons) == ("INCONCLUSIVE", ("29 seeds evaluated (30 required)",))


def test_go_with_tiny_absolute_harm_is_flagged() -> None:
    seeds = [_seed(s, Fraction(2), m1=Fraction(1, 1_000)) for s in range(30)]
    decision = decide(seeds, all_runs_valid=True, identity_passed=True)
    assert (decision.outcome, decision.concentrated_but_small) == ("GO", True)
