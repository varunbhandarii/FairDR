"""Astraea-style projected attainment ratios, within-tenant order, resumes and micro-scenarios.

Expected values are derived by hand from the baseline specification, section 6 and the
section 9 hand-runs: rho_u = (A_u + G_u x (end - now)) / (quota_u x end).
"""

from collections.abc import Sequence
from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import JobState
from fairdr.policies.api import Action, CancelPause, ClusterView, Pause, Resume, TenantUsageView
from fairdr.policies.baselines import AstraeaStyle, ChargeCursorState, TenantQuota
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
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

POLICY = AstraeaStyle()
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))


def usage(**gpu_minutes: int) -> tuple[TenantUsageView, ...]:
    return tuple(TenantUsageView(name, value * MINUTE) for name, value in gpu_minutes.items())


def shed(
    specs: tuple[TenantSpec, ...],
    drafts: Sequence[JobDraft],
    need_w: int,
    attained: tuple[TenantUsageView, ...],
) -> list[Action]:
    probe = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT, tenant_usage=attained)
    event = replace(EVENT, target_w=probe.reserved_power_w - need_w)
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=event, tenant_usage=attained)
    return POLICY.on_signal(view, event, POLICY.init_state(specs))[0]


def test_name_and_initial_state() -> None:
    assert POLICY.name == "astraea-style"
    assert POLICY.init_state(TWO) == ChargeCursorState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None
    )


def test_toy1_rotates_from_a_to_b_and_the_prune_keeps_j3() -> None:
    # A_A = A_B = 320 GPU-min at minute 40: rho_A = rho_B = 1, tie to A, which picks J1
    # (attained tie, lower ID). rho_A = 15/22 < 1, so B picks J3; the prune drops J1.
    value = replace(toy1(), tenant_usage=usage(A=320, B=320))
    assert value.active_event is not None
    assert POLICY.on_signal(value, value.active_event, POLICY.init_state(value.tenants))[0] == [
        Pause(3)
    ]


def test_toy2_events_go_to_a_b_a() -> None:
    # Notices at 50, 170 and 290 with J1 paused [60, 120) and J2 paused [180, 240):
    # E1 rho 1 = 1, tie to A; E2 rho_A 3/4 < rho_B 1, so B; E3 rho 5/6 = 5/6, tie to A.
    base = toy2()
    assert base.active_event is not None
    expected = []
    for notice, a_minutes, b_minutes, end in ((50, 50, 50, 120), (170, 110, 170, 240)):
        event = replace(
            base.active_event,
            notice_ms=notice * MINUTE,
            start_ms=(notice + 10) * MINUTE,
            end_ms=end * MINUTE,
        )
        value = replace(
            base,
            now_ms=notice * MINUTE,
            active_event=event,
            tenant_usage=usage(A=16 * a_minutes, B=8 * b_minutes),
        )
        expected.append(POLICY.on_signal(value, event, POLICY.init_state(base.tenants))[0])
    third = replace(
        base.active_event, notice_ms=290 * MINUTE, start_ms=300 * MINUTE, end_ms=360 * MINUTE
    )
    value = replace(
        base,
        now_ms=290 * MINUTE,
        active_event=third,
        tenant_usage=usage(A=16 * 230, B=8 * 230),
    )
    expected.append(POLICY.on_signal(value, third, POLICY.init_state(base.tenants))[0])
    assert expected == [[Pause(1)], [Pause(2)], [Pause(1)]]


def test_over_served_tenant_with_small_jobs_sheds_first_despite_less_relief() -> None:
    drafts = (JobDraft(1, "A", 1), JobDraft(2, "B", 8))
    # rho_A = (10,000 + 70) / 880 > rho_B = 560 / 880: A's one-GPU job sheds.
    assert shed(TWO, drafts, 100, usage(A=10_000, B=0)) == [Pause(1)]
    # Without that history B's eight running GPUs project more service, so B sheds.
    assert shed(TWO, drafts, 100, usage(A=0, B=0)) == [Pause(2)]


def test_most_attained_job_first_within_the_tenant_then_lowest_id() -> None:
    drafts = (
        JobDraft(1, "A", 1, progress_ms=10 * MINUTE),
        JobDraft(2, "A", 2, progress_ms=10 * MINUTE, rollback_ms=5 * MINUTE),
        JobDraft(3, "A", 1, progress_ms=30 * MINUTE, state_enter_ms=35 * MINUTE),
        JobDraft(4, "A", 3, progress_ms=10 * MINUTE),
    )
    one = tenants(("A", 1))
    # gpus x executed: J1 10, J2 30 (rolled-back work counts), J3 30, J4 30 GPU-min; time in
    # the current state does not count. J2 has the lowest ID of the tie.
    assert shed(one, drafts, 100, usage(A=0)) == [Pause(2)]


def test_candidates_without_positive_relief_are_skipped() -> None:
    flat = replace(POWER, allocated_idle_w=POWER.bare_idle_w)
    drafts = (JobDraft(1, "A", 8, active_gpu_w=0), JobDraft(2, "B", 1))
    attained = usage(A=10_000, B=0)
    probe = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT, power=flat)
    event = replace(EVENT, target_w=probe.reserved_power_w - 1)
    view = cluster_view(
        TWO, drafts, now_ms=40 * MINUTE, event=event, power=flat, tenant_usage=attained
    )
    assert POLICY.on_signal(view, event, POLICY.init_state(TWO))[0] == [Pause(2)]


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


def test_least_served_tenant_resumes_first() -> None:
    specs = tenants(("A", 1), ("B", 2))
    drafts = (
        JobDraft(1, "A", 1, JobState.PAUSED, state_enter_ms=1),
        JobDraft(2, "B", 1, JobState.PAUSED, state_enter_ms=9),
        JobDraft(3, "B", 1, JobState.PAUSED, state_enter_ms=5),
    )
    # Per quota GPU: A 100 / 8 > B 100 / 16, so B resumes first.
    view = cluster_view(specs, drafts, now_ms=200 * MINUTE, tenant_usage=usage(A=100, B=100))
    state = POLICY.init_state(specs)
    assert POLICY.on_headroom(view, state) == ([Resume(3), Resume(2), Resume(1)], state)


def test_notice_headroom_withdraws_unneeded_plans_before_their_checkpoint() -> None:
    drafts = (JobDraft(1, "A", 4), JobDraft(3, "B", 8, ckpt_stall_ms=MINUTE))
    probe = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w)
    plan = pause_plan(3, event, checkpoint_begin_ms=49 * MINUTE)
    view = cluster_view(TWO, drafts, now_ms=45 * MINUTE, event=event, plans=(plan,))
    assert POLICY.on_headroom(view, POLICY.init_state(TWO))[0] == [CancelPause(3)]


@given(cluster_views(), st.booleans())
def test_random_views_give_well_formed_compliant_minimal_actions(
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
        reordered = replace(
            view, jobs=tuple(reversed(view.jobs)), tenant_usage=tuple(reversed(view.tenant_usage))
        )
        assert POLICY.on_signal(reordered, event, state) == (actions, after)
        deadline = event.start_ms
    else:
        actions, after = POLICY.on_headroom(view, state)
        assert POLICY.on_headroom(view, state) == (actions, after)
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
