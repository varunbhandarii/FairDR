from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.policies.fairdr import FairDR
from tests.policy_cases import toy1
from tests.unit.test_fairdr_ledger import charge


@given(
    st.lists(st.integers(1, 8), min_size=1, max_size=20),
    st.integers(0, 100000),
    st.integers(0, 100000),
)
def test_interval_debt_is_quota_capped_and_rollback_is_never_capped(
    gangs: list[int],
    duration: int,
    rollback: int,
) -> None:
    policy = FairDR(FairDRConfig())
    initial = policy.init_state(toy1().tenants)
    for entries in (gangs, list(reversed(gangs))):
        state = initial
        for identifier, gpus in enumerate(entries, start=1):
            state = policy.on_charge(
                charge(identifier, identifier, "A", "defer", 0, duration, gpus), state
            )
        state = policy.on_charge(
            charge(len(entries) + 1, 1, "A", "rollback", duration, duration, 8, rollback), state
        )
        assert state.debts[0].charged_gpu_ms == min(8, sum(entries)) * duration + 8 * rollback
    assert initial.debts[0].charged_gpu_ms == 0
