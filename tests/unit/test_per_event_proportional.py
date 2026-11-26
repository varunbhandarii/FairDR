"""Per-event proportional shares, carry, tenant-local prune, held victims and kept splits.

Expected selections are derived by hand from the baseline specification: running GPUs
at 240 W reserve 240 W and free 210 W each (bare idle 30 W), so a job's relief is
210 W per GPU and its tenant's draw 240 W per GPU.
"""

from collections.abc import Sequence
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import JobState
from fairdr.policies.api import Action, CancelPause, ClusterView, Pause, Resume
from fairdr.policies.baselines import (
    EventOrder,
    PerEventProportional,
    ProportionalState,
    TenantDraw,
    TenantQuota,
)
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from tests.fixtures.views import (
    ALLOCATED,
    JobDraft,
    cluster_view,
    cluster_views,
    pause_plan,
    tenants,
)
from tests.policy_cases import MINUTE, toy1, toy2
from tests.unit.test_fairdr_ledger import charge

POLICY = PerEventProportional(FairDRConfig())
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))
THREE = tenants(("A", 1), ("B", 1), ("C", 1))


def shed(specs: tuple[TenantSpec, ...], drafts: Sequence[JobDraft], need_w: int) -> list[Action]:
    probe = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - need_w)
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=event)
    return POLICY.on_signal(view, event, POLICY.init_state(specs))[0]


def test_name_and_initial_state() -> None:
    assert POLICY.name == "per-event-proportional"
    assert POLICY.init_state(TWO) == ProportionalState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None, (), False, None, ()
    )


def test_toy1_splits_the_need_and_selects_j1_and_j3() -> None:
    # Draws 1,920 W each; shares 576 W; A first by bytes picks J1 (rank 674.7 > 474.6),
    # frees 840 W and carries 264 W; B owes 312 W and picks J3.
    value = toy1()
    assert value.active_event is not None
    actions, state = POLICY.on_signal(value, value.active_event, POLICY.init_state(value.tenants))
    assert actions == [Pause(1), Pause(3)]
    assert (state.event_id, state.draws) == (1, (TenantDraw("A", 1_920), TenantDraw("B", 1_920)))


def test_toy2_overshoot_of_the_larger_tenant_covers_the_smaller_at_every_event() -> None:
    # Draws 3,840 vs 1,920 W; shares 1,120 / 560 W; J1 frees 3,360 W, the carry covers B.
    value = toy2()
    assert value.active_event is not None
    state = POLICY.init_state(value.tenants)
    first, state = POLICY.on_signal(value, value.active_event, state)
    assert first == [Pause(1)]
    # No memory: a whole-event charge on A leaves the next event's decision unchanged.
    state = POLICY.on_charge(charge(1, 1, "A", "pause", 60 * MINUTE, 120 * MINUTE, 16), state)
    second_event = replace(value.active_event, event_id=2)
    second, _ = POLICY.on_signal(replace(value, active_event=second_event), second_event, state)
    assert second == first


def test_a_tenant_without_candidates_owes_nothing_and_the_need_splits_by_draw() -> None:
    # A draws 1,920 W, B 960 W, C nothing (its only job is paused). Need 2,100 W gives
    # shares 1,400 / 700 W. A takes J1 then J2 (1,680 W), carrying 280 W; B owes 420 W,
    # which J3 frees exactly.
    drafts = (
        JobDraft(1, "A", 4),
        JobDraft(2, "A", 4),
        JobDraft(3, "B", 2),
        JobDraft(4, "B", 2),
        JobDraft(5, "C", 8, JobState.PAUSED),
    )
    assert shed(THREE, drafts, 2_100) == [Pause(1), Pause(2), Pause(3)]


def test_tail_sweep_covers_a_tenant_that_ran_out() -> None:
    # B: J2 (4 GPUs at 240 W: draw 960, relief 840) and J3 (1 GPU idling at 60 W: draw 60,
    # relief 30); A: J1 (8 GPUs at 60 W: draw 480, relief 240). Need 1,100 W: B first owes
    # 748 W, J2 carries 92 W; A owes 260 W but J1 frees only 240 W, leaving 20 W short.
    # The tail sweep then takes B's J3.
    drafts = (
        JobDraft(1, "A", 8, active_gpu_w=60),
        JobDraft(2, "B", 4),
        JobDraft(3, "B", 1, active_gpu_w=60),
    )
    assert shed(TWO, drafts, 1_100) == [Pause(2), Pause(1), Pause(3)]


def test_compliant_notice_selects_nothing_but_records_the_split() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(2, "B", 2))
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=replace(EVENT, target_w=10**6))
    assert view.active_event is not None
    actions, state = POLICY.on_signal(view, view.active_event, POLICY.init_state(TWO))
    assert actions == []
    assert state.draws == (TenantDraw("A", 960), TenantDraw("B", 480))


def test_infeasible_cap_returns_every_positive_relief_candidate() -> None:
    drafts = (
        JobDraft(1, "A", 4),
        JobDraft(2, "A", 4, JobState.RESTORING),
        JobDraft(3, "B", 8, JobState.CHECKPOINTING),
        JobDraft(4, "B", 8, JobState.QUEUED),
    )
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    actions = POLICY.on_signal(view, EVENT, POLICY.init_state(TWO))[0]
    assert sorted(action.job_id for action in actions if isinstance(action, Pause)) == [1, 2, 3]


def _held_view(now_min: int, event: CurtailmentEvent) -> ClusterView:
    drafts = (
        JobDraft(1, "A", 4, JobState.PAUSED, state_enter_ms=50 * MINUTE, pause_cause_event_id=1),
        JobDraft(2, "B", 1, JobState.PAUSED, state_enter_ms=5 * MINUTE, pause_cause_event_id=0),
        JobDraft(3, "B", 8, JobState.PAUSED, state_enter_ms=50 * MINUTE, pause_cause_event_id=1),
    )
    return cluster_view(TWO, drafts, now_ms=now_min * MINUTE, event=event)


def test_victims_are_held_until_the_event_ends_while_earlier_victims_resume() -> None:
    roomy = replace(EVENT, target_w=10**6)
    state = POLICY.init_state(TWO)
    # Headroom mid-event (a completion freed power): only the earlier event's job resumes.
    assert POLICY.on_headroom(_held_view(60, roomy), state)[0] == [Resume(2)]
    # At CAP_END and afterwards everything resumes in the default order.
    for now_min in (110, 200):
        view = replace(_held_view(60, roomy), now_ms=now_min * MINUTE, active_event=None)
        assert POLICY.on_headroom(view, state)[0] == [Resume(2), Resume(1), Resume(3)]


def test_notice_reprune_keeps_the_events_split_after_a_completion() -> None:
    # Toy 1 after notice: plans J1 (A) and J3 (B), split 1,920 / 1,920 W. If J2 (A)
    # finishes during notice, the need falls to 312 W. With the kept split A still owes
    # 156 W and keeps J1, so B's J3 is withdrawn: the completion in A does not move the
    # burden to B. Without the event's split the plans are re-ranked and J1 is withdrawn.
    event = replace(EVENT, target_w=0)
    full = (JobDraft(1, "A", 4), JobDraft(2, "A", 4), JobDraft(3, "B", 8))
    probe = cluster_view(TWO, full, now_ms=40 * MINUTE, event=event)
    event = replace(event, target_w=probe.reserved_power_w - 1_152)
    notice = cluster_view(TWO, full, now_ms=40 * MINUTE, event=event)
    actions, state = POLICY.on_signal(notice, event, POLICY.init_state(TWO))
    assert actions == [Pause(1), Pause(3)]
    plans = tuple(pause_plan(job, event, checkpoint_begin_ms=49 * MINUTE) for job in (1, 3))
    later = cluster_view(TWO, (full[0], full[2]), now_ms=45 * MINUTE, event=event, plans=plans)
    assert POLICY.on_headroom(later, state)[0] == [CancelPause(3)]
    fresh = POLICY.init_state(TWO)
    assert POLICY.on_headroom(later, fresh)[0] == [CancelPause(1)]


def test_extra_victims_mid_event_use_the_events_split() -> None:
    # Over the cap by 1,000 W at minute 60. The notice split (B 1,920 W, A 960 W) puts B
    # first: B owes 667 W, J2 frees 1,680 W and the carry covers A. The current draws are
    # equal (1,920 W each), so without the split A goes first and J1 is taken instead.
    drafts = (JobDraft(1, "A", 8), JobDraft(2, "B", 8))
    probe = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 1_000)
    view = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=event)
    split = replace(
        POLICY.init_state(TWO),
        event_id=1,
        draws=(TenantDraw("B", 1_920), TenantDraw("A", 960)),
    )
    assert POLICY.on_headroom(view, split)[0] == [Pause(2)]
    assert POLICY.on_headroom(view, POLICY.init_state(TWO))[0] == [Pause(1)]


@given(cluster_views(), st.booleans())
def test_random_views_give_well_formed_deterministic_actions(
    view: ClusterView, signal: bool
) -> None:
    state = POLICY.init_state(view.tenants)
    event = view.active_event
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = {
        job.job_id for job in view.jobs if job.state in ALLOCATED and job.job_id not in planned
    }
    if event is not None and view.now_ms < event.start_ms and signal:
        actions, after = POLICY.on_signal(view, event, state)
        assert POLICY.on_signal(view, event, state) == (actions, after)
        reordered = replace(
            view,
            tenants=tuple(reversed(view.tenants)),
            jobs=tuple(reversed(view.jobs)),
            allocations=tuple(reversed(view.allocations)),
            tenant_usage=tuple(reversed(view.tenant_usage)),
        )
        assert POLICY.on_signal(reordered, event, state)[0] == actions
        deadline = event.start_ms
    else:
        actions, after = POLICY.on_headroom(view, state)
        assert POLICY.on_headroom(view, state) == (actions, after)
        deadline = view.now_ms if event is None else max(view.now_ms, event.start_ms)
    pauses = [action.job_id for action in actions if isinstance(action, Pause)]
    resumes = [action.job_id for action in actions if isinstance(action, Resume)]
    cancels = [action.job_id for action in actions if isinstance(action, CancelPause)]
    assert len(pauses) == len(set(pauses)) and set(pauses) <= candidates
    assert not (pauses and resumes)
    if event is not None and view.now_ms < event.end_ms:
        held = {
            job.job_id
            for job in view.jobs
            if job.state is JobState.PAUSED and job.pause_cause_event_id == event.event_id
        }
        assert not held.intersection(resumes)
    assert set(cancels) <= planned
    if not pauses:
        return
    assert event is not None
    remaining = replace(
        view, pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancels)
    )
    if projected_reserved_w(remaining, pauses, deadline_ms=deadline) > event.target_w:
        for job_id in candidates.difference(pauses):
            assert marginal_relief_w(remaining, pauses, job_id, deadline_ms=deadline) <= 0


def test_seeded_order_breaks_equal_draws_and_larger_draw_still_goes_first() -> None:
    # Equal draws of 1,920 W and a need of 840 W: the event's first-ordered tenant, B,
    # sheds its gang; its overshoot covers A. A larger draw still goes first whatever the
    # seeded order says.
    seeded = PerEventProportional(FairDRConfig(), (EventOrder(1, ("B", "A")),))
    drafts = [JobDraft(1, "A", 8), JobDraft(2, "B", 8)]
    probe = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 840)
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=event)
    actions, state = seeded.on_signal(view, event, seeded.init_state(TWO))
    assert actions == [Pause(2)]
    assert state.draws == (TenantDraw("B", 1_920), TenantDraw("A", 1_920))
    unequal = [JobDraft(1, "A", 8), JobDraft(2, "B", 4)]
    probe = cluster_view(TWO, unequal, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 840)
    view = cluster_view(TWO, unequal, now_ms=40 * MINUTE, event=event)
    assert seeded.on_signal(view, event, seeded.init_state(TWO))[1].draws[0].tenant == "A"


@pytest.mark.parametrize(
    "orders",
    [
        (EventOrder(2, ("A", "B")), EventOrder(1, ("A", "B"))),
        (EventOrder(1, ("A", "B")), EventOrder(1, ("B", "A"))),
        (EventOrder(1, ("A", "A")),),
        (EventOrder(-1, ("A", "B")),),
    ],
)
def test_event_orders_are_listed_once_in_increasing_event_id(
    orders: tuple[EventOrder, ...],
) -> None:
    with pytest.raises(ValueError):
        PerEventProportional(FairDRConfig(), orders)


def test_event_orders_must_cover_the_tenants_and_the_events_seen() -> None:
    with pytest.raises(ValueError, match="every tenant"):
        PerEventProportional(FairDRConfig(), (EventOrder(1, ("A",)),)).init_state(TWO)
    seeded = PerEventProportional(FairDRConfig(), (EventOrder(2, ("A", "B")),))
    drafts = [JobDraft(1, "A", 8), JobDraft(2, "B", 8)]
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    with pytest.raises(ValueError, match="event 1"):
        seeded.on_signal(view, EVENT, seeded.init_state(TWO))
