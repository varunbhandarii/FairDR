from dataclasses import replace
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.policies.api import ClusterView
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.common import headroom_actions, signal_actions
from fairdr.policies.fairdr import FairDR
from tests.policy_cases import job, view
from tests.unit.test_fairdr_ledger import charge


@st.composite
def policy_views(draw: st.DrawFn) -> ClusterView:
    first = draw(st.integers(1, 8))
    second = draw(st.integers(1, 16))
    jobs = (
        job(
            1,
            "A",
            first,
            draw(st.integers(1, 1000)),
            ckpt_stall_ms=draw(st.integers(0, 2000)),
            restore_ms=draw(st.integers(0, 5000)),
        ),
        job(
            2,
            "B",
            second,
            draw(st.integers(1, 1000)),
            ckpt_stall_ms=draw(st.integers(0, 2000)),
            restore_ms=draw(st.integers(0, 5000)),
        ),
    )
    return view(
        jobs,
        (TenantSpec("A", 8, (0,)), TenantSpec("B", 16, (1, 2))),
        CurtailmentEvent(1, 500, 1000, 10000, draw(st.integers(0, 5760))),
    )


@given(policy_views(), st.integers(0, 10**9), st.integers(0, 10**9))
def test_eta_zero_matches_unit_weight_contract_even_with_unequal_debt(
    value: ClusterView,
    first: int,
    second: int,
) -> None:
    config = FairDRConfig(eta=Decimal(0))
    policy = FairDR(config)
    state = policy.init_state(value.tenants)
    state = policy.on_charge(charge(1, 1, "A", "rollback", 0, 0, 1, first), state)
    state = policy.on_charge(charge(2, 2, "B", "rollback", 0, 0, 1, second), state)
    assert value.active_event is not None
    weights = {tenant.tenant: Decimal(1) for tenant in value.tenants}
    actions, state = policy.on_signal(value, value.active_event, state)
    assert actions == signal_actions(
        value, value.active_event, weights=weights, config=config, fallback=False
    )
    active = replace(value, now_ms=1000, cap_w=value.active_event.target_w)
    assert policy.on_headroom(active, state)[0] == headroom_actions(
        active, weights=weights, config=config, fallback=False
    )


@pytest.mark.integration
@given(policy_views())
def test_eta_zero_matches_teammate_throughput_greedy_adapter(value: ClusterView) -> None:
    """Automatically becomes a live cross-policy property when the baseline merges."""
    config = FairDRConfig(eta=Decimal(0))
    fairdr = FairDR(config)
    greedy = ThroughputGreedy(config)
    try:
        greedy_state = greedy.init_state(value.tenants)
    except NotImplementedError:
        pytest.skip("ThroughputGreedy implementation has not been supplied by its owner")
    assert value.active_event is not None
    assert (
        fairdr.on_signal(value, value.active_event, fairdr.init_state(value.tenants))[0]
        == (greedy.on_signal(value, value.active_event, greedy_state)[0])
    )
