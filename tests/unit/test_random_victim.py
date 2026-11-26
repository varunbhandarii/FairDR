"""Random victim: HyPP's RandR floor on the event's seeded tenant order.

Expected values are derived by hand from the pinned stream keys of
``baseline.event_tenant_order`` (tests/unit/test_rng.py and the derivations below).
"""

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.api import CancelPause, ClusterView, Pause, Resume
from fairdr.policies.baselines import ChargeCursorState, EventOrder, RandomVictim, TenantQuota
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from fairdr.workload.attributes import event_tenant_orders
from tests.fixtures.micro import run, rv1, victims
from tests.fixtures.views import ALLOCATED, JobDraft, cluster_view, cluster_views, tenants
from tests.policy_cases import MINUTE

EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))


def test_name_and_initial_state() -> None:
    policy = RandomVictim((EventOrder(1, ("B", "A")),))
    assert policy.name == "random-victim"
    assert policy.init_state(TWO) == ChargeCursorState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None
    )
    with pytest.raises(ValueError, match="every tenant"):
        RandomVictim((EventOrder(1, ("B",)),)).init_state(TWO)


def test_rv1_cuts_each_drawn_tenant_as_far_as_needed_in_the_seeded_order() -> None:
    # Seed 0 orders (keys by tenant, event): E1 A 0x0218 < B 0x0a98 < C 0x3038;
    # E2 C 0x4ecc < B 0x5753 < A 0x7e67; E3 B 0x53a8 < A 0x6904 < C 0x99cd.
    # E1: A's gang frees 1,680 >= 1,000. E2: C gives J4 and J5 (840), then B's J2 (1,680);
    # the prune drops J5 (1,260 still compliant). E3: B gives J2 and J3 (840 each).
    inputs = rv1()
    policy = RandomVictim(
        event_tenant_orders(0, ("A", "B", "C"), (e.event_id for e in inputs.events))
    )
    assert [order.tenants for order in policy.event_orders] == [
        ("A", "B", "C"),
        ("C", "B", "A"),
        ("B", "A", "C"),
    ]
    outcome = run(inputs, policy)
    assert outcome.picks == {1: [1], 2: [4, 2], 3: [2, 3]}
    assert victims(outcome) == [[1], [2, 4], [2, 3]]


def test_order_is_needed_only_when_a_selection_is_made() -> None:
    policy = RandomVictim(())
    drafts = [JobDraft(1, "A", 8), JobDraft(2, "B", 8)]
    roomy = replace(EVENT, target_w=10**6)
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=roomy)
    assert policy.on_signal(view, roomy, policy.init_state(TWO))[0] == []
    tight = replace(EVENT, target_w=view.reserved_power_w - 840)
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=tight)
    with pytest.raises(ValueError, match="event 1"):
        policy.on_signal(view, tight, policy.init_state(TWO))


def test_extra_victims_continue_in_the_events_order() -> None:
    # Over the cap by 500 W mid-event: B, first in the event's order, gives its 4-GPU job.
    policy = RandomVictim((EventOrder(1, ("B", "A")),))
    drafts = [JobDraft(1, "A", 8), JobDraft(2, "B", 4)]
    probe = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 500)
    view = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=event)
    assert policy.on_headroom(view, policy.init_state(TWO))[0] == [Pause(2)]


@given(cluster_views(), st.booleans(), st.integers(0, 3))
def test_random_views_give_well_formed_compliant_minimal_actions(
    view: ClusterView, signal: bool, seed: int
) -> None:
    event = view.active_event
    names = [spec.tenant for spec in view.tenants]
    policy = RandomVictim(
        event_tenant_orders(seed, names, () if event is None else (event.event_id,))
    )
    state = policy.init_state(view.tenants)
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = {
        job.job_id for job in view.jobs if job.state in ALLOCATED and job.job_id not in planned
    }
    if event is not None and view.now_ms < event.start_ms and signal:
        actions, after = policy.on_signal(view, event, state)
        reordered = replace(
            view,
            tenants=tuple(reversed(view.tenants)),
            jobs=tuple(reversed(view.jobs)),
            allocations=tuple(reversed(view.allocations)),
        )
        assert policy.on_signal(reordered, event, state) == (actions, after)
        deadline = event.start_ms
    else:
        actions, after = policy.on_headroom(view, state)
        assert policy.on_headroom(view, state) == (actions, after)
        deadline = view.now_ms if event is None else max(view.now_ms, event.start_ms)
    assert after == state
    pauses = [action.job_id for action in actions if isinstance(action, Pause)]
    resumes = [action.job_id for action in actions if isinstance(action, Resume)]
    cancels = [action.job_id for action in actions if isinstance(action, CancelPause)]
    assert len(pauses) == len(set(pauses)) and set(pauses) <= candidates
    assert not (pauses and resumes)
    if not pauses:
        return
    assert event is not None
    remaining = replace(
        view, pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancels)
    )
    if projected_reserved_w(remaining, pauses, deadline_ms=deadline) <= event.target_w:
        for job_id in pauses:
            reduced = [entry for entry in pauses if entry != job_id]
            assert projected_reserved_w(remaining, reduced, deadline_ms=deadline) > event.target_w
    else:
        for job_id in candidates.difference(pauses):
            assert marginal_relief_w(remaining, pauses, job_id, deadline_ms=deadline) <= 0
