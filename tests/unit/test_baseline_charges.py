"""Every baseline and reference policy validates charge records against the run's tenant
table as FairDR does."""

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from fairdr.config import FairDRConfig
from fairdr.model.inputs import TenantSpec
from fairdr.model.records import DirectCharge
from fairdr.policies import baselines
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.attributes import event_tenant_orders
from tests.unit.test_fairdr_ledger import charge

SCORING = FairDRConfig(eta=Decimal(0))
SPECS = (TenantSpec("b", 8, (1,)), TenantSpec("A", 16, (2, 3)), TenantSpec("B", 8, (0,)))
TIERS = tuple(baselines.TenantTier(name, 1) for name in ("A", "B", "b"))
BASELINES: dict[str, Callable[[], CurtailmentPolicy[Any]]] = {
    "throughput-greedy": lambda: baselines.ThroughputGreedy(SCORING),
    "per-event-proportional": lambda: baselines.PerEventProportional(SCORING),
    "hypp-cumulative-watts": lambda: baselines.HyPPCumulativeWatts(SCORING),
    "astraea-style": baselines.AstraeaStyle,
    "fixed-priority": lambda: baselines.FixedPriority(TIERS),
    "round-robin-burden": baselines.RoundRobinBurden,
    "equal-cap": lambda: baselines.EqualCapByEntitlement(SCORING),
    "random-victim": lambda: baselines.RandomVictim(event_tenant_orders(0, ("A", "B", "b"), ())),
    "themis-style": lambda: baselines.ThemisStyle(SCORING),
    "hypp-no-memory": lambda: baselines.HyPPCumulativeWatts(SCORING, "none"),
    "hypp-daily-reset": lambda: baselines.HyPPCumulativeWatts(SCORING, "day"),
    "hypp-decayed": lambda: baselines.HyPPCumulativeWatts(SCORING, "decay"),
    "horizon-planner": lambda: baselines.HorizonPlanner(SCORING, True),
    "horizon-planner-no-forecast": lambda: baselines.HorizonPlanner(SCORING, False),
    "least-debt-first": lambda: LeastDebtFirst(SCORING),
    "water-filling": lambda: WaterFilling(SCORING),
}
LEDGER = ("least-debt-first", "water-filling")
"""Policies that keep FairDR's debt ledger, so a valid charge also moves their debts."""
REPLAY = (
    charge(1, 7, "A", "pause", 0, 10, 16),
    charge(2, 8, "B", "rollback", 10, 10, 8, 5),
    charge(9, 9, "b", "restore", 10, 12, 8),
)


def _fresh(name: str, specs: tuple[TenantSpec, ...] = SPECS) -> tuple[Any, Any]:
    policy = BASELINES[name]()
    try:
        return policy, policy.init_state(specs)
    except NotImplementedError as error:
        pytest.skip(f"Not implemented yet ({name}): {error}")


def _invalid_tenant_charges() -> list[DirectCharge]:
    valid = charge(5, 1, "A", "pause", 0, 10, 2)
    return [
        replace(valid, tenant="C"),
        replace(valid, tenant="a"),
        replace(valid, tenant=""),
        replace(valid, tenant=None),  # type: ignore[arg-type]
        replace(valid, tenant="B", gpus=9, gpu_ms=90),
        replace(valid, kind="rollback", interval_end_ms=0, gpus=17, gpu_ms=170),
    ]


@pytest.mark.parametrize("name", BASELINES)
def test_state_carries_the_tenant_table_in_utf8_order_whatever_the_input_order(
    name: str,
) -> None:
    _, state = _fresh(name)
    _, reverse = _fresh(name, tuple(reversed(SPECS)))
    assert state == reverse
    if isinstance(state, baselines.HyPPState):
        table = state.watt_time
    elif isinstance(state, FairDRState):
        table = state.debts
    else:
        table = state.tenants
    assert [(row.tenant, row.quota_gpus) for row in table] == [("A", 16), ("B", 8), ("b", 8)]


@pytest.mark.parametrize("record", _invalid_tenant_charges())
@pytest.mark.parametrize("name", BASELINES)
def test_unknown_tenants_and_over_quota_charges_fail_as_they_fail_for_fairdr(
    name: str, record: DirectCharge
) -> None:
    policy, state = _fresh(name)
    state = policy.on_charge(charge(4, 1, "A", "pause", 0, 10, 2), state)
    fairdr = FairDR(SCORING)
    ledger = fairdr.on_charge(charge(4, 1, "A", "pause", 0, 10, 2), fairdr.init_state(SPECS))
    with pytest.raises(ValueError):
        fairdr.on_charge(record, ledger)
    with pytest.raises(ValueError):
        policy.on_charge(record, state)


@pytest.mark.parametrize("name", [name for name in BASELINES if name not in LEDGER])
def test_valid_replay_at_quota_advances_only_the_cursor_and_repeats_fail(name: str) -> None:
    policy, state = _fresh(name)
    initial = state
    for record in REPLAY:
        state = policy.on_charge(record, state)
    assert state.last_charge_record_id == 9
    assert replace(state, last_charge_record_id=None) == initial
    with pytest.raises(ValueError, match="increase strictly"):
        policy.on_charge(charge(9, 9, "b", "restore", 12, 14, 8), state)


@pytest.mark.parametrize("name", LEDGER)
def test_valid_replay_at_quota_charges_fairdrs_ledger_and_repeats_fail(name: str) -> None:
    policy, state = _fresh(name)
    fairdr = FairDR(SCORING)
    ledger = fairdr.init_state(SPECS)
    for record in REPLAY:
        state = policy.on_charge(record, state)
        ledger = fairdr.on_charge(record, ledger)
    assert state == ledger
    assert state.last_charge_record_id == 9
    assert [row.charged_gpu_ms for row in state.debts] == [160, 40, 16]
    with pytest.raises(ValueError, match="increase strictly"):
        policy.on_charge(charge(9, 9, "b", "restore", 12, 14, 8), state)


@pytest.mark.parametrize(
    "specs",
    [(), (TenantSpec("A", 8, (0,)), TenantSpec("A", 8, (1,))), (TenantSpec("A", 0, ()),)],
)
@pytest.mark.parametrize("name", BASELINES)
def test_init_state_rejects_what_fairdr_rejects(name: str, specs: tuple[TenantSpec, ...]) -> None:
    policy = BASELINES[name]()
    with pytest.raises((ValueError, NotImplementedError)) as error:
        policy.init_state(specs)
    if error.type is NotImplementedError:
        pytest.skip(f"Not implemented yet ({name})")
    with pytest.raises(ValueError):
        FairDR(SCORING).init_state(specs)
