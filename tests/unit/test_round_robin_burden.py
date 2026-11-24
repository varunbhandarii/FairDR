"""Round-robin pointer, turn order, pruned turns, headroom picks and micro-scenarios.

Expected values are derived by hand from the baseline specification, section 8 and the
section 9 hand-runs: a running GPU at 240 W frees 210 W.
"""

from collections.abc import Sequence
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import JobState
from fairdr.policies.api import CancelPause, ClusterView, Pause, Resume
from fairdr.policies.baselines import RoundRobinBurden, RoundRobinState, TenantQuota
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from tests.fixtures.views import (
    ALLOCATED,
    POWER,
    JobDraft,
    cluster_view,
    cluster_views,
    tenants,
)
from tests.policy_cases import MINUTE, toy1, toy2

POLICY = RoundRobinBurden()
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))
THREE = tenants(("A", 1), ("B", 1), ("C", 1))


def shed(
    specs: tuple[TenantSpec, ...], drafts: Sequence[JobDraft], need_w: int, state: RoundRobinState
) -> tuple[list[int], int]:
    probe = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - need_w)
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=event)
    actions, after = POLICY.on_signal(view, event, state)
    return [action.job_id for action in actions], after.pointer


def test_name_and_initial_pointer_at_the_first_tenant_by_bytes() -> None:
    assert POLICY.name == "round-robin-burden"
    specs = tenants(("b", 1), ("B", 1))
    assert POLICY.init_state(tuple(reversed(specs))) == RoundRobinState(
        0, (TenantQuota("B", 8), TenantQuota("b", 8)), None
    )


def test_toy1_prune_drops_j1_and_the_pointer_returns_to_a() -> None:
    # A: J1 (relief tie with J2, lower ID); B: J3; the prune drops J1; last survivor is
    # B's, so the pointer moves to A.
    value = toy1()
    assert value.active_event is not None
    actions, state = POLICY.on_signal(value, value.active_event, POLICY.init_state(value.tenants))
    assert actions == [Pause(3)]
    assert state.pointer == 0


def test_toy2_turns_go_a_b_a() -> None:
    value = toy2()
    assert value.active_event is not None
    state = POLICY.init_state(value.tenants)
    picks = []
    for _ in range(3):
        actions, state = POLICY.on_signal(value, value.active_event, state)
        picks.append((actions, state.pointer))
    assert picks == [([Pause(1)], 1), ([Pause(2)], 0), ([Pause(1)], 1)]


def test_a_tenant_whose_pick_was_pruned_keeps_its_turn() -> None:
    # A gives J1 (210 W), B gives J2 (1,680 W), which alone covers 1,000 W: J1 is pruned,
    # the last survivor is B's, so A is first again at the next event.
    drafts = (JobDraft(1, "A", 1), JobDraft(2, "B", 8))
    state = POLICY.init_state(TWO)
    assert shed(TWO, drafts, 1_000, state) == ([2], 0)


def test_turns_skip_tenants_without_positive_relief_and_wrap() -> None:
    flat = replace(POWER, allocated_idle_w=POWER.bare_idle_w)
    drafts = (
        JobDraft(1, "A", 2),
        JobDraft(2, "B", 8, active_gpu_w=0),
        JobDraft(3, "C", 2),
        JobDraft(4, "A", 4),
    )
    state = replace(POLICY.init_state(THREE), pointer=1)
    probe = cluster_view(THREE, drafts, now_ms=40 * MINUTE, event=EVENT, power=flat)
    event = replace(EVENT, target_w=probe.reserved_power_w - 1_500)
    view = cluster_view(THREE, drafts, now_ms=40 * MINUTE, event=event, power=flat)
    actions, after = POLICY.on_signal(view, event, state)
    # From B (nothing to free) to C (J3, 420 W) to A (J4, 840 W before J1) to B again
    # and C (none left) and A (J1, 420 W): 1,680 W >= 1,500 W. The prune drops nothing.
    assert actions == [Pause(3), Pause(4), Pause(1)]
    assert after.pointer == 1


def test_largest_relief_then_lowest_job_id_within_the_tenant() -> None:
    one = tenants(("A", 2))
    drafts = (JobDraft(5, "A", 4), JobDraft(3, "A", 4), JobDraft(1, "A", 2))
    assert shed(one, drafts, 100, POLICY.init_state(one)) == ([3], 0)


def test_headroom_extra_victims_advance_the_pointer() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(2, "B", 4))
    probe = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 500)
    view = cluster_view(TWO, drafts, now_ms=60 * MINUTE, event=event)
    state = replace(POLICY.init_state(TWO), pointer=1)
    assert POLICY.on_headroom(view, state) == ([Pause(2)], replace(state, pointer=0))


def test_resumes_in_the_default_order_and_keep_the_pointer() -> None:
    drafts = (
        JobDraft(1, "B", 1, JobState.PAUSED, state_enter_ms=5),
        JobDraft(2, "A", 1, JobState.PAUSED, state_enter_ms=5),
        JobDraft(3, "A", 1, JobState.PAUSED, state_enter_ms=1),
    )
    view = cluster_view(TWO, drafts, now_ms=200 * MINUTE)
    state = replace(POLICY.init_state(TWO), pointer=1)
    assert POLICY.on_headroom(view, state) == ([Resume(3), Resume(2), Resume(1)], state)


def test_infeasible_cap_returns_every_positive_relief_candidate() -> None:
    drafts = (
        JobDraft(1, "A", 4),
        JobDraft(2, "A", 4, JobState.RESTORING),
        JobDraft(3, "B", 8, JobState.CHECKPOINTING),
        JobDraft(4, "B", 8, JobState.QUEUED),
    )
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    actions, state = POLICY.on_signal(view, EVENT, POLICY.init_state(TWO))
    assert actions == [Pause(1), Pause(3), Pause(2)]
    assert state.pointer == 1


def test_a_pointer_outside_the_table_is_rejected() -> None:
    value = toy1()
    assert value.active_event is not None
    state = replace(POLICY.init_state(value.tenants), pointer=2)
    with pytest.raises(ValueError, match="pointer"):
        POLICY.on_signal(value, value.active_event, state)


@given(cluster_views(), st.booleans(), st.data())
def test_random_views_give_well_formed_compliant_minimal_actions(
    view: ClusterView, signal: bool, data: st.DataObject
) -> None:
    state = replace(
        POLICY.init_state(view.tenants),
        pointer=data.draw(st.integers(0, len(view.tenants) - 1)),
    )
    event = view.active_event
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = {
        job.job_id for job in view.jobs if job.state in ALLOCATED and job.job_id not in planned
    }
    if event is not None and view.now_ms < event.start_ms and signal:
        actions, after = POLICY.on_signal(view, event, state)
        reordered = replace(view, jobs=tuple(reversed(view.jobs)))
        assert POLICY.on_signal(reordered, event, state) == (actions, after)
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
    if not pauses:
        assert after == state
        return
    names = [spec.tenant for spec in view.tenants]
    last = next(job.tenant for job in view.jobs if job.job_id == pauses[-1])
    assert after.pointer == (names.index(last) + 1) % len(names)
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
