"""Equal cap by entitlement: Carbon Responder's B1 (Eq. 9) and HyPP's PropR1, quota = budget.

Expected values are derived by hand. A tenant's draw is 240 W per running GPU and its
relief 210 W per GPU; the cap level L is in watts per quota GPU and tenant u owes
max(draw_u - L * quota_u, 0).
"""

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState
from fairdr.policies.api import CancelPause, ClusterView, Pause, Resume
from fairdr.policies.baselines import (
    EqualCapByEntitlement,
    EventOrder,
    HyPPCumulativeWatts,
    PerEventProportional,
    ProportionalState,
    TenantDraw,
    TenantQuota,
    equal_cap_shares,
)
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from fairdr.workload.attributes import event_tenant_orders
from tests.fixtures.micro import c1, ec2, run, victims
from tests.fixtures.views import ALLOCATED, JobDraft, cluster_view, cluster_views, tenants
from tests.policy_cases import MINUTE

CONFIG = FairDRConfig(eta=Decimal(0))
POLICY = EqualCapByEntitlement(CONFIG)
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))


def test_name_and_initial_state() -> None:
    assert POLICY.name == "equal-cap"
    assert POLICY.init_state(TWO) == ProportionalState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None, (), False, None, ()
    )


@pytest.mark.parametrize(
    ("draws", "quotas", "need", "expected"),
    [
        # C1: utilization A 240, B 120 W per GPU. B stays under L = (3,840 - 1,680)/16 = 135.
        ((("A", 3_840), ("B", 1_920)), {"A": 16, "B": 16}, 1_680, {"A": 1_680, "B": 0}),
        # EC2: equal draws, B at 240 and A at 120 W per GPU; L = (1,920 - 840)/8 = 135.
        ((("A", 1_920), ("B", 1_920)), {"A": 16, "B": 8}, 840, {"A": 0, "B": 840}),
        # Both above the level: L = (5,760 - 2,400)/32 = 105, owing 2,160 and 240.
        ((("A", 3_840), ("B", 1_920)), {"A": 16, "B": 16}, 2_400, {"A": 2_160, "B": 240}),
        # A need at or beyond the total takes every draw; no need takes nothing.
        ((("A", 3_840), ("B", 1_920)), {"A": 16, "B": 16}, 9_000, {"A": 3_840, "B": 1_920}),
        ((("A", 3_840), ("B", 1_920)), {"A": 16, "B": 16}, 0, {"A": 0, "B": 0}),
        # Three tenants: L = (1,000 + 700 - 1,000)/(3 + 7) = 70, exactly C's own ratio.
        (
            (("A", 1_000), ("B", 700), ("C", 350)),
            {"A": 3, "B": 7, "C": 5},
            1_000,
            {"A": 790, "B": 210, "C": 0},
        ),
    ],
)
def test_shares_overflow_one_common_cap_per_quota_gpu(
    draws: tuple[tuple[str, int], ...],
    quotas: dict[str, int],
    need: int,
    expected: dict[str, int],
) -> None:
    rows = [TenantDraw(tenant, draw) for tenant, draw in draws]
    assert equal_cap_shares(rows, quotas, need) == {k: Fraction(v) for k, v in expected.items()}


@given(
    st.lists(st.tuples(st.integers(1, 10_000), st.integers(1, 64)), min_size=1, max_size=6),
    st.integers(0, 70_000),
)
def test_shares_meet_the_need_at_one_level(rows: list[tuple[int, int]], need: int) -> None:
    draws = [TenantDraw(f"t{index}", draw) for index, (draw, _) in enumerate(rows)]
    quotas = {f"t{index}": quota for index, (_, quota) in enumerate(rows)}
    shares = equal_cap_shares(draws, quotas, need)
    assert sum(shares.values()) == min(need, sum(draw for draw, _ in rows))
    owing = [row for row in draws if shares[row.tenant] > 0]
    levels = {(row.draw_w - shares[row.tenant]) / quotas[row.tenant] for row in owing}
    assert len(levels) <= 1
    for row in draws:
        assert 0 <= shares[row.tenant] <= row.draw_w
        if levels and shares[row.tenant] == 0:
            assert Fraction(row.draw_w, quotas[row.tenant]) <= next(iter(levels))


def test_c1_equal_cap_puts_the_whole_need_on_the_tenant_above_the_level() -> None:
    # Owes A 1,680 W, B 0 (B draws 120 W per quota GPU, under L = 135): A pauses four
    # 2-GPU jobs, its greedy-rank maximums J1 to J4. Per-event proportional took 3 and 1.
    assert victims(run(c1(), POLICY)) == [[1, 2, 3, 4]]


def test_ec2_entitlement_proportional_and_hypp_disagree_on_equal_draws() -> None:
    # Equal draws of 1,920 W; A uses half its quota of 16, B all of its 8.
    # Equal cap: B owes the full 840 W (L = 135 > A's 120), so B pauses J5 and J6.
    # Proportional by draw: 420 W each, one job each (byte-order tie, A first).
    # HyPP-style: A 420 * 60 / 16 = 1,575 < B 3,150 -> A; then A 3,150 = B 3,150 -> A.
    assert victims(run(ec2(), POLICY)) == [[5, 6]]
    assert victims(run(ec2(), PerEventProportional(CONFIG))) == [[1, 5]]
    assert victims(run(ec2(), HyPPCumulativeWatts(CONFIG))) == [[1, 2]]


def test_victims_are_held_and_the_split_is_kept_for_the_event() -> None:
    drafts = (
        JobDraft(1, "A", 4, JobState.PAUSED, state_enter_ms=50 * MINUTE, pause_cause_event_id=1),
        JobDraft(2, "B", 1, JobState.PAUSED, state_enter_ms=5 * MINUTE, pause_cause_event_id=0),
    )
    roomy = replace(EVENT, target_w=10**6)
    view = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=roomy)
    assert POLICY.on_headroom(view, POLICY.init_state(TWO))[0] == [Resume(2)]
    after = replace(view, now_ms=120 * MINUTE, active_event=None)
    assert POLICY.on_headroom(after, POLICY.init_state(TWO))[0] == [Resume(2), Resume(1)]


def test_seeded_order_breaks_equal_utilization() -> None:
    # Equal draws and quotas, need 840 W: the event's first-ordered tenant sheds its gang.
    seeded = EqualCapByEntitlement(CONFIG, (EventOrder(1, ("B", "A")),))
    drafts = [JobDraft(1, "A", 8), JobDraft(2, "B", 8)]
    probe = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 840)
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=event)
    actions, state = seeded.on_signal(view, event, seeded.init_state(TWO))
    assert actions == [Pause(2)]
    assert [row.tenant for row in state.draws] == ["B", "A"]
    assert POLICY.on_signal(view, event, POLICY.init_state(TWO))[0] == [Pause(1)]


@given(cluster_views(), st.booleans())
def test_random_views_give_well_formed_deterministic_actions(
    view: ClusterView, signal: bool
) -> None:
    names = [spec.tenant for spec in view.tenants]
    event = view.active_event
    policy = EqualCapByEntitlement(
        CONFIG, event_tenant_orders(7, names, () if event is None else (event.event_id,))
    )
    state = policy.init_state(view.tenants)
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = {
        job.job_id for job in view.jobs if job.state in ALLOCATED and job.job_id not in planned
    }
    if event is not None and view.now_ms < event.start_ms and signal:
        actions, after = policy.on_signal(view, event, state)
        assert policy.on_signal(view, event, state) == (actions, after)
        reordered = replace(
            view,
            tenants=tuple(reversed(view.tenants)),
            jobs=tuple(reversed(view.jobs)),
            allocations=tuple(reversed(view.allocations)),
            tenant_usage=tuple(reversed(view.tenant_usage)),
        )
        assert policy.on_signal(reordered, event, state)[0] == actions
        deadline = event.start_ms
    else:
        actions, after = policy.on_headroom(view, state)
        assert policy.on_headroom(view, state) == (actions, after)
        deadline = view.now_ms if event is None else max(view.now_ms, event.start_ms)
    pauses = [action.job_id for action in actions if isinstance(action, Pause)]
    resumes = [action.job_id for action in actions if isinstance(action, Resume)]
    cancels = [action.job_id for action in actions if isinstance(action, CancelPause)]
    assert len(pauses) == len(set(pauses)) and set(pauses) <= candidates
    assert not (pauses and resumes)
    assert set(cancels) <= planned
    if event is not None and view.now_ms < event.end_ms:
        held = {
            job.job_id
            for job in view.jobs
            if job.state is JobState.PAUSED and job.pause_cause_event_id == event.event_id
        }
        assert not held.intersection(resumes)
    if not pauses:
        return
    assert event is not None
    remaining = replace(
        view, pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancels)
    )
    if projected_reserved_w(remaining, pauses, deadline_ms=deadline) > event.target_w:
        for job_id in candidates.difference(pauses):
            assert marginal_relief_w(remaining, pauses, job_id, deadline_ms=deadline) <= 0
