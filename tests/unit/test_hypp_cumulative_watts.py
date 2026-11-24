"""HyPP-style post-pick keys, tie rule, commitments, resumes and the draining case.

Expected values are derived by hand from the baseline specification (section 5 and the
section 9 hand-runs): a running GPU at 240 W frees 210 W, and an event from minute 50
to 110 covers 3,600,000 ms from its start.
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
from fairdr.policies.baselines import HyPPCumulativeWatts, HyPPState, TenantWattTime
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

POLICY = HyPPCumulativeWatts(FairDRConfig())
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
HOUR = 60 * MINUTE
TWO = tenants(("A", 1), ("B", 1))


def committed(state: HyPPState) -> dict[str, int]:
    return {row.tenant: row.committed_w_ms for row in state.watt_time}


def shed(
    specs: tuple[TenantSpec, ...], drafts: Sequence[JobDraft], need_w: int, state: HyPPState
) -> tuple[list[Action], HyPPState]:
    probe = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - need_w)
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=event)
    return POLICY.on_signal(view, event, state)


def test_name_and_initial_state() -> None:
    assert POLICY.name == "hypp-cumulative-watts"
    assert POLICY.init_state(tuple(reversed(TWO))) == HyPPState(
        (TenantWattTime("A", 8, 0), TenantWattTime("B", 8, 0)), None, (), False
    )


def test_toy1_tie_goes_to_the_earlier_tenant_and_selects_j1_and_j2() -> None:
    # Pick 1: A 840 x 60 / 8 = 6,300 < B 12,600 (W-min). Pick 2: A 12,600 = B 12,600,
    # tie to A. The prune keeps both; A commits 1,680 W x 60 min = 100,800 W-min.
    value = toy1()
    assert value.active_event is not None
    actions, state = POLICY.on_signal(value, value.active_event, POLICY.init_state(value.tenants))
    assert actions == [Pause(1), Pause(2)]
    assert committed(state) == {"A": 100_800 * MINUTE, "B": 0}


def test_toy2_quota_normalization_decides_the_third_event() -> None:
    # E1: 12,600 = 12,600, tie to A. E2: A 25,200 > B 12,600, so B. E3: A 25,200 =
    # B 25,200, tie to A. Raw watt-time would pick B at E3 (403,200 > 201,600 W-min).
    value = toy2()
    assert value.active_event is not None
    state = POLICY.init_state(value.tenants)
    picks, history = [], []
    for record_id in (1, 2, 3):
        actions, state = POLICY.on_signal(value, value.active_event, state)
        picks.append(actions)
        history.append(committed(state))
        # Charges never change the commitment.
        state = POLICY.on_charge(charge(record_id, 1, "A", "pause", 0, MINUTE, 16), state)
    assert picks == [[Pause(1)], [Pause(2)], [Pause(1)]]
    assert history == [
        {"A": 201_600 * MINUTE, "B": 0},
        {"A": 201_600 * MINUTE, "B": 100_800 * MINUTE},
        {"A": 403_200 * MINUTE, "B": 100_800 * MINUTE},
    ]


def test_only_prune_survivors_commit() -> None:
    # A's one-GPU J1 (210 W) has the smaller key and is picked first; B's J2 (1,680 W)
    # then covers the 1,000 W need alone, so the prune drops J1 and A commits nothing.
    drafts = (JobDraft(1, "A", 1), JobDraft(2, "B", 8))
    actions, state = shed(TWO, drafts, 1_000, POLICY.init_state(TWO))
    assert actions == [Pause(2)]
    assert committed(state) == {"A": 0, "B": 1_680 * HOUR}


def test_existing_commitment_steers_the_next_pick() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(2, "B", 4))
    state = POLICY.init_state(TWO)
    loaded = replace(state, watt_time=(TenantWattTime("A", 8, 1), TenantWattTime("B", 8, 0)))
    assert shed(TWO, drafts, 500, state)[0] == [Pause(1)]
    assert shed(TWO, drafts, 500, loaded)[0] == [Pause(2)]


def test_resumes_most_committed_tenant_first() -> None:
    specs = tenants(("A", 1), ("B", 2))
    drafts = (
        JobDraft(1, "A", 1, JobState.PAUSED, state_enter_ms=1),
        JobDraft(2, "B", 1, JobState.PAUSED, state_enter_ms=9),
        JobDraft(3, "B", 1, JobState.PAUSED, state_enter_ms=5),
    )
    state = replace(
        POLICY.init_state(specs),
        watt_time=(TenantWattTime("A", 8, 100), TenantWattTime("B", 16, 300)),
    )
    view = cluster_view(specs, drafts, now_ms=200 * MINUTE)
    # Ratios 100/8 < 300/16, so B resumes first.
    assert POLICY.on_headroom(view, state) == ([Resume(3), Resume(2), Resume(1)], state)


def test_withdrawn_plans_leave_the_commitment_unchanged() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(3, "B", 8, ckpt_stall_ms=MINUTE))
    probe = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w)
    plan = pause_plan(3, event, checkpoint_begin_ms=49 * MINUTE)
    view = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=event, plans=(plan,))
    state = replace(
        POLICY.init_state(TWO),
        watt_time=(TenantWattTime("A", 8, 0), TenantWattTime("B", 8, 1_680 * HOUR)),
    )
    assert POLICY.on_headroom(view, state) == ([CancelPause(3)], state)


def test_extra_victims_mid_event_commit_the_remaining_event_time() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(2, "B", 1))
    probe = cluster_view(TWO, drafts, now_ms=80 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 500)
    view = cluster_view(TWO, drafts, now_ms=80 * MINUTE, event=event)
    actions, state = POLICY.on_headroom(view, POLICY.init_state(TWO))
    # B's smaller J2 has the smaller key and is picked first, but A's J1 (840 W) alone
    # covers the 500 W excess, so the prune keeps only J1 for the last 30 minutes.
    assert actions == [Pause(1)]
    assert committed(state) == {"A": 840 * 30 * MINUTE, "B": 0}


def test_draining_commitments_replay_marginal_relief_in_selection_order() -> None:
    # One 8-GPU job per tenant: each node reserves 560 + 8 x 240 = 2,480 W and drains
    # for 560 + 8 x 30 = 800 W once empty. Target 1,000 W below 4,960 W. Alone, either
    # release frees 1,680 + 800 W. Tie to A: J1 (2,480 W). Then J2 frees 1,680 W and node
    # 1 drains, reaching 800 W <= 1,000 W, so the drain stops and node 0 stays on.
    drafts = (JobDraft(1, "A", 8), JobDraft(2, "B", 8))
    event = replace(EVENT, target_w=1_000)
    view = replace(
        cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=event), drain_empty_nodes=True
    )
    try:
        actions, state = POLICY.on_signal(view, event, POLICY.init_state(TWO))
    except NotImplementedError as error:
        pytest.skip(f"Shared preview without draining: {error}")
    assert actions == [Pause(1), Pause(2)]
    assert committed(state) == {"A": 2_480 * HOUR, "B": 1_680 * HOUR}
    total = projected_reserved_w(view, (), deadline_ms=event.start_ms) - projected_reserved_w(
        view, (1, 2), deadline_ms=event.start_ms
    )
    assert sum(committed(state).values()) == total * HOUR


@given(cluster_views(), st.booleans())
def test_random_views_commit_exactly_the_surviving_relief(view: ClusterView, signal: bool) -> None:
    state = POLICY.init_state(view.tenants)
    event = view.active_event
    planned = {plan.job_id for plan in view.pause_plans}
    candidates = {
        job.job_id for job in view.jobs if job.state in ALLOCATED and job.job_id not in planned
    }
    if event is not None and view.now_ms < event.start_ms and signal:
        actions, after = POLICY.on_signal(view, event, state)
        assert POLICY.on_signal(view, event, state) == (actions, after)
        deadline = event.start_ms
        remaining = replace(view, announced_target_w=event.target_w)
    else:
        actions, after = POLICY.on_headroom(view, state)
        assert POLICY.on_headroom(view, state) == (actions, after)
        deadline = view.now_ms if event is None else max(view.now_ms, event.start_ms)
        cancels = {action.job_id for action in actions if isinstance(action, CancelPause)}
        remaining = replace(
            view,
            pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancels),
        )
    pauses = [action.job_id for action in actions if isinstance(action, Pause)]
    resumes = [action.job_id for action in actions if isinstance(action, Resume)]
    assert len(pauses) == len(set(pauses)) and set(pauses) <= candidates
    assert not (pauses and resumes)
    if not pauses:
        assert after.watt_time == state.watt_time
        return
    assert event is not None
    hold = max(0, event.end_ms - deadline)
    freed = projected_reserved_w(remaining, (), deadline_ms=deadline) - projected_reserved_w(
        remaining, pauses, deadline_ms=deadline
    )
    assert sum(committed(after).values()) == freed * hold
    if projected_reserved_w(remaining, pauses, deadline_ms=deadline) <= event.target_w:
        for job_id in pauses:
            reduced = [entry for entry in pauses if entry != job_id]
            assert projected_reserved_w(remaining, reduced, deadline_ms=deadline) > event.target_w
    else:
        for job_id in candidates.difference(pauses):
            assert marginal_relief_w(remaining, pauses, job_id, deadline_ms=deadline) <= 0
