from decimal import Decimal
from typing import Any, get_args

import pytest

from fairdr.config import FairDRConfig, PolicyName, RunConfig
from fairdr.experiments.identity import make_run_identity
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import (
    AstraeaStyle,
    ChargeCursorState,
    EqualCapByEntitlement,
    FixedPriority,
    GreedyState,
    HorizonPlanner,
    HyPPCumulativeWatts,
    HyPPState,
    PerEventProportional,
    ProportionalState,
    RandomVictim,
    RoundRobinBurden,
    RoundRobinState,
    TenantTier,
    ThemisStyle,
    ThroughputGreedy,
)
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.policies.limits import LeastDebtFirst, WaterFilling

TOPOLOGY = {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]}


def test_every_policy_satisfies_the_protocol_and_has_a_config_name() -> None:
    scoring = FairDRConfig()
    fairdr: CurtailmentPolicy[FairDRState] = FairDR(scoring)
    greedy: CurtailmentPolicy[GreedyState] = ThroughputGreedy(scoring)
    proportional: CurtailmentPolicy[ProportionalState] = PerEventProportional(scoring)
    hypp: CurtailmentPolicy[HyPPState] = HyPPCumulativeWatts(scoring)
    astraea: CurtailmentPolicy[ChargeCursorState] = AstraeaStyle()
    fixed: CurtailmentPolicy[ChargeCursorState] = FixedPriority((TenantTier("A", 0),))
    round_robin: CurtailmentPolicy[RoundRobinState] = RoundRobinBurden()
    equal_cap: CurtailmentPolicy[ProportionalState] = EqualCapByEntitlement(scoring)
    policies: list[CurtailmentPolicy[Any]] = [fairdr, greedy, proportional, hypp, astraea]
    policies += [fixed, round_robin, equal_cap]
    random_victim: CurtailmentPolicy[ChargeCursorState] = RandomVictim(())
    policies.append(random_victim)
    themis_style: CurtailmentPolicy[ChargeCursorState] = ThemisStyle(scoring)
    policies.append(themis_style)
    hypp_no_memory: CurtailmentPolicy[HyPPState] = HyPPCumulativeWatts(scoring, "none")
    policies.append(hypp_no_memory)
    hypp_daily_reset: CurtailmentPolicy[HyPPState] = HyPPCumulativeWatts(scoring, "day")
    policies.append(hypp_daily_reset)
    hypp_decayed: CurtailmentPolicy[HyPPState] = HyPPCumulativeWatts(scoring, "decay")
    policies.append(hypp_decayed)
    horizon_planner: CurtailmentPolicy[GreedyState] = HorizonPlanner(scoring, True)
    policies.append(horizon_planner)
    horizon_planner_no_forecast: CurtailmentPolicy[GreedyState] = HorizonPlanner(scoring, False)
    policies.append(horizon_planner_no_forecast)
    least_debt_first: CurtailmentPolicy[FairDRState] = LeastDebtFirst(scoring)
    policies.append(least_debt_first)
    water_filling: CurtailmentPolicy[FairDRState] = WaterFilling(scoring)
    policies.append(water_filling)
    names = [p.name for p in policies]
    assert sorted(names) == sorted(get_args(PolicyName.__value__))


@pytest.mark.parametrize(
    "tiers",
    [
        (TenantTier("B", 0), TenantTier("A", 1)),
        (TenantTier("A", 0), TenantTier("A", 1)),
        (TenantTier("A", 3),),
        (TenantTier("A", -1),),
    ],
)
def test_fixed_priority_rejects_unsorted_duplicate_or_out_of_range_tiers(
    tiers: tuple[TenantTier, ...],
) -> None:
    with pytest.raises(ValueError):
        FixedPriority(tiers)


def test_scoring_values_are_exact_decimals() -> None:
    from_float = RunConfig.model_validate(
        {"topology": TOPOLOGY, "policy": {"scoring": {"eta": 0.1, "lambda_per_gpu_ms": 1e-6}}}
    )
    from_text = RunConfig.model_validate(
        {"topology": TOPOLOGY, "policy": {"scoring": {"eta": "0.1"}}}
    )
    assert from_float.policy.scoring.eta == Decimal("0.1") == from_text.policy.scoring.eta
    assert from_float.policy.scoring.lambda_per_gpu_ms == Decimal("0.000001")


def test_policy_name_is_part_of_run_identity() -> None:
    fairdr = RunConfig.model_validate({"topology": TOPOLOGY})
    greedy = RunConfig.model_validate(
        {"topology": TOPOLOGY, "policy": {"name": "throughput-greedy"}}
    )
    ids = [
        make_run_identity(c, git_commit="a" * 40, lockfile=b"lock", inputs_sha256="0" * 64).run_id
        for c in (fairdr, greedy)
    ]
    assert ids[0] != ids[1]
