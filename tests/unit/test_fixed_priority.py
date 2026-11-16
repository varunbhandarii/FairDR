"""Fixed-priority tiers, selection order, prune, resumes and micro-scenarios."""

from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import JobState
from fairdr.policies.api import Action, CancelPause, ClusterView, Pause, Resume
from fairdr.policies.baselines import ChargeCursorState, FixedPriority, TenantQuota, TenantTier
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from fairdr.rng import DrawKey, uniform_int
from tests.fixtures.views import (
    ALLOCATED,
    POWER,
    JobDraft,
    cluster_view,
    cluster_views,
    pause_plan,
    tenants,
)
from tests.policy_cases import MINUTE, toy1, toy2
from tests.unit.test_fairdr_ledger import charge
from tests.unit.test_throughput_greedy import _invalid_charges

EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))


def drawn_tiers(root_seed: int, names: Sequence[str]) -> tuple[TenantTier, ...]:
    """Tiers from stream baseline.tenant_tier, as the experiment runner materializes them."""
    return tuple(
        TenantTier(name, uniform_int(DrawKey(root_seed, "baseline.tenant_tier", name), 0, 2))
        for name in sorted(names, key=lambda name: name.encode("utf-8"))
    )


def policy(**tiers: int) -> FixedPriority:
    return FixedPriority(tuple(TenantTier(name, tier) for name, tier in sorted(tiers.items())))


def shed(
    fixed: FixedPriority, specs: tuple[TenantSpec, ...], drafts: Sequence[JobDraft], need_w: int
) -> list[Action]:
    """Notice-time actions when ``need_w`` watts must be shed."""
    probe = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - need_w)
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=event)
    return fixed.on_signal(view, event, fixed.init_state(specs))[0]


@pytest.mark.parametrize(("root_seed", "expected"), [(0, (2, 0)), (1, (1, 0))])
def test_tier_vectors_shed_tenant_b_on_both_toys(root_seed: int, expected: tuple[int, int]) -> None:
    tiers = drawn_tiers(root_seed, ("B", "A"))
    assert tuple(entry.tier for entry in tiers) == expected
    fixed = FixedPriority(tiers)
    first = toy1()
    assert first.active_event is not None
    assert fixed.on_signal(first, first.active_event, fixed.init_state(first.tenants))[0] == [
        Pause(3)
    ]
    second = toy2()
    assert second.active_event is not None
    state = fixed.init_state(second.tenants)
    for record_id in (1, 2, 3):
        actions, state = fixed.on_signal(second, second.active_event, state)
        assert actions == [Pause(2)]
        # History-free: a full-event charge on B leaves the next decision unchanged.
        state = fixed.on_charge(
            charge(record_id, 2, "B", "pause", 60 * MINUTE, 120 * MINUTE, 8), state
        )


def test_lowest_tier_sheds_first_even_with_less_relief() -> None:
    drafts = (JobDraft(1, "A", 1), JobDraft(2, "B", 8))
    assert shed(policy(A=0, B=1), TWO, drafts, 100) == [Pause(1)]
    assert shed(policy(A=1, B=0), TWO, drafts, 100) == [Pause(2)]


def test_prune_drops_a_low_tier_pick_the_next_pick_made_redundant() -> None:
    # J1 frees 210 W of the 1,000 W needed, so J2 is picked too; J2 alone then suffices.
    drafts = (JobDraft(1, "A", 1), JobDraft(2, "B", 8))
    assert shed(policy(A=0, B=1), TWO, drafts, 1_000) == [Pause(2)]


def test_largest_relief_first_within_a_tier_then_tenant_bytes_then_job_id() -> None:
    wide = tenants(("A", 2), ("B", 1))
    drafts = (JobDraft(1, "A", 2), JobDraft(5, "A", 4), JobDraft(4, "B", 4), JobDraft(3, "A", 4))
    assert shed(policy(A=0, B=0), wide, drafts, 100) == [Pause(3)]
    drafts = (JobDraft(1, "A", 2), JobDraft(4, "B", 4))
    assert shed(policy(A=0, B=0), TWO, drafts, 100) == [Pause(4)]


def test_one_shared_tier_degenerates_to_largest_relief_first() -> None:
    drafts = (JobDraft(1, "A", 2), JobDraft(2, "B", 8), JobDraft(3, "A", 6))
    assert shed(policy(A=1, B=1), TWO, drafts, 100) == [Pause(2)]


def test_candidates_without_positive_relief_are_skipped() -> None:
    # Allocated idle equals bare idle, so a job drawing nothing frees nothing when paused.
    flat = replace(POWER, allocated_idle_w=POWER.bare_idle_w)
    drafts = (JobDraft(1, "A", 8, active_gpu_w=0), JobDraft(2, "B", 1))
    probe = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT, power=flat)
    event = replace(EVENT, target_w=probe.reserved_power_w - 1)
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=event, power=flat)
    fixed = policy(A=0, B=1)
    assert fixed.on_signal(view, event, fixed.init_state(TWO))[0] == [Pause(2)]


def test_infeasible_cap_returns_every_positive_relief_candidate() -> None:
    drafts = (
        JobDraft(1, "A", 4),
        JobDraft(2, "A", 4, JobState.RESTORING),
        JobDraft(3, "B", 8, JobState.CHECKPOINTING),
        JobDraft(4, "B", 8, JobState.QUEUED),
    )
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    fixed = policy(A=2, B=0)
    actions = fixed.on_signal(view, EVENT, fixed.init_state(TWO))[0]
    assert actions == [Pause(3), Pause(1), Pause(2)]


def test_resumes_highest_tier_first_then_entry_time_tenant_and_job_id() -> None:
    specs = tenants(("A", 1), ("B", 1), ("C", 1))
    drafts = (
        JobDraft(1, "A", 1, JobState.PAUSED, state_enter_ms=5),
        JobDraft(2, "B", 1, JobState.PAUSED, state_enter_ms=10),
        JobDraft(3, "C", 1, JobState.PAUSED, state_enter_ms=1),
        JobDraft(4, "B", 1, JobState.PAUSED, state_enter_ms=3),
        JobDraft(6, "B", 1, JobState.PAUSED, state_enter_ms=3),
        JobDraft(5, "A", 1),
    )
    fixed = policy(A=0, B=2, C=1)
    for event in (None, replace(EVENT, target_w=10**9)):
        now = 200 * MINUTE if event is None else 60 * MINUTE
        view = cluster_view(specs, drafts, now_ms=now, event=event)
        actions, state = fixed.on_headroom(view, fixed.init_state(specs))
        assert actions == [Resume(4), Resume(6), Resume(2), Resume(3), Resume(1)]
        assert state == ChargeCursorState(tuple(TenantQuota(name, 8) for name in "ABC"), None)


def test_over_cap_headroom_returns_only_pauses_by_tier() -> None:
    drafts = (
        JobDraft(1, "A", 1),
        JobDraft(2, "B", 4),
        JobDraft(3, "B", 1, JobState.PAUSED, state_enter_ms=1),
    )
    probe = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 1)
    view = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=event)
    fixed = policy(A=1, B=0)
    assert fixed.on_headroom(view, fixed.init_state(TWO))[0] == [Pause(2)]


def test_notice_headroom_withdraws_unneeded_plans_before_their_checkpoint() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(3, "B", 8, ckpt_stall_ms=MINUTE))
    probe = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w)
    plan = pause_plan(3, event, checkpoint_begin_ms=49 * MINUTE)
    view = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=event, plans=(plan,))
    fixed = policy(A=1, B=0)
    assert fixed.on_headroom(view, fixed.init_state(TWO))[0] == [CancelPause(3)]
    needed = replace(event, target_w=probe.reserved_power_w - 1)
    view = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=needed, plans=(plan,))
    assert fixed.on_headroom(view, fixed.init_state(TWO))[0] == []


def test_every_tenant_needs_a_tier_and_tiers_must_be_integers() -> None:
    with pytest.raises(ValueError, match="no priority tier"):
        policy(A=0).init_state(TWO)
    assert policy(A=0, B=1, C=2).init_state(TWO) == ChargeCursorState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None
    )
    with pytest.raises(ValueError):
        FixedPriority((TenantTier("A", True),))
    with pytest.raises(ValueError):
        policy(A=0).init_state(())


@pytest.mark.parametrize("record", _invalid_charges())
def test_invalid_charges_are_rejected(record: Any) -> None:
    fixed = policy(A=0)
    state = fixed.on_charge(charge(4, 1, "A", "pause", 0, 10, 2), fixed.init_state(TWO[:1]))
    assert state == ChargeCursorState((TenantQuota("A", 8),), 4)
    with pytest.raises(ValueError):
        fixed.on_charge(record, state)


def _sort_key(fixed: FixedPriority, view: ClusterView, job_id: int) -> tuple[int, int, bytes, int]:
    job = next(job for job in view.jobs if job.job_id == job_id)
    tier = next(entry.tier for entry in fixed.tenant_tiers if entry.tenant == job.tenant)
    return (-tier, job.state_enter_ms, job.tenant.encode("utf-8"), job.job_id)


@given(cluster_views(), st.data())
def test_random_views_give_well_formed_compliant_minimal_actions(
    view: ClusterView, data: st.DataObject
) -> None:
    fixed = FixedPriority(
        tuple(TenantTier(spec.tenant, data.draw(st.integers(0, 2))) for spec in view.tenants)
    )
    state = fixed.init_state(view.tenants)
    event = view.active_event
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = [
        job.job_id for job in view.jobs if job.state in ALLOCATED and job.job_id not in planned
    ]
    paused = {job.job_id for job in view.jobs if job.state is JobState.PAUSED}
    if event is not None and view.now_ms < event.start_ms and data.draw(st.booleans()):
        actions, after = fixed.on_signal(view, event, state)
        assert fixed.on_signal(view, event, state) == (actions, after)
        deadline = event.start_ms
    else:
        actions, after = fixed.on_headroom(view, state)
        assert fixed.on_headroom(view, state) == (actions, after)
        deadline = view.now_ms if event is None else max(view.now_ms, event.start_ms)
    assert after == state
    pauses = [action.job_id for action in actions if isinstance(action, Pause)]
    resumes = [action.job_id for action in actions if isinstance(action, Resume)]
    cancels = [action.job_id for action in actions if isinstance(action, CancelPause)]
    assert len(pauses) == len(set(pauses)) and set(pauses) <= set(candidates)
    assert not (pauses and resumes)
    assert resumes == sorted(resumes, key=lambda job_id: _sort_key(fixed, view, job_id))
    assert set(resumes) <= paused - planned
    if resumes:
        assert set(resumes) == paused - planned
    if event is None or view.now_ms >= event.start_ms:
        assert not cancels
    else:
        withdrawable = {
            plan.job_id
            for plan in view.pause_plans
            if view.now_ms
            < (
                plan.checkpoint_begin_ms
                if plan.checkpoint_begin_ms is not None
                else plan.deadline_ms
            )
        }
        assert set(cancels) <= withdrawable
    if not pauses:
        return
    assert event is not None
    remaining = replace(
        view, pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancels)
    )
    projection = projected_reserved_w(remaining, pauses, deadline_ms=deadline)
    if projection <= event.target_w:
        for job_id in pauses:
            reduced = [entry for entry in pauses if entry != job_id]
            assert projected_reserved_w(remaining, reduced, deadline_ms=deadline) > event.target_w
    else:
        for job_id in set(candidates).difference(pauses):
            assert marginal_relief_w(remaining, pauses, job_id, deadline_ms=deadline) <= 0
