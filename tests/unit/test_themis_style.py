"""Themis-style tenant finish-time ratios, the protected fraction, resumes and random views.

Expected values are derived by hand: rho_u = sum g * T_sh / sum g * T_id over the tenant's
live jobs, T_sh = now - submit + remaining (+ the pause delay), T_id = max(service, floor)
* max(1, D_u / quota_u) with D_u the GPUs of the tenant's live jobs.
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
from fairdr.policies.baselines import ChargeCursorState, TenantQuota, ThemisStyle
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from tests.fixtures.micro import run, th2, victims
from tests.fixtures.views import ALLOCATED, JobDraft, cluster_view, cluster_views, tenants
from tests.policy_cases import MINUTE

CONFIG = FairDRConfig(eta=Decimal(0))
POLICY = ThemisStyle(CONFIG)
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
TWO = tenants(("A", 1), ("B", 1))


def test_name_initial_state_and_knob() -> None:
    assert POLICY.name == "themis-style"
    assert POLICY.fair_fraction == Fraction(4, 5)
    assert POLICY.init_state(TWO) == ChargeCursorState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None
    )
    for bad in (Fraction(-1, 5), Fraction(6, 5), 0.8):
        with pytest.raises(ValueError):
            ThemisStyle(CONFIG, bad)  # type: ignore[arg-type]


def test_th2_the_worst_off_tenant_is_protected_from_a_cheaper_pause() -> None:
    # At notice 150: A's live job J6 (queued until 100) has T_sh = 150 + 2,950 = 3,100
    # against T_id = 3,000, rho_A = 31/30; B to E sit at 600/600 = 1. floor(0.2 * 5) = 1
    # tenant is protected, A. Among B to E a pause gives 660/600 = 1.1 each; ties go by
    # relief, then tenant bytes: B's J2. Unprotected (f = 1), pausing J6 gives 3,160/3,000
    # < 1.1, so A's job is taken; with everyone protected (f = 0) the fallback pass agrees.
    assert victims(run(th2(), POLICY)) == [[2]]
    assert victims(run(th2(), ThemisStyle(CONFIG, Fraction(1)))) == [[6]]
    assert victims(run(th2(), ThemisStyle(CONFIG, Fraction(0)))) == [[6]]


def test_ratios_scale_the_ideal_by_the_tenants_contention() -> None:
    # Tenant A, quota 8, three 4-GPU jobs (one queued): D = 12, so each T_id is
    # 120 * max(1, 12 / 8) = 180 min. At minute 40 with 20 min of progress each running
    # job has T_sh = 40 + 100 = 140; the queued job 40 + 120 = 160. rho_A = (140 + 140 +
    # 160) * 4 / (3 * 180 * 4) = 440/540 = 22/27. B's single 2-GPU job: T_sh = 40 + 30 = 70
    # against 60 (D = 2 < 8), so 7/6.
    drafts = [
        JobDraft(1, "A", 4, predicted_service_ms=120 * MINUTE, progress_ms=20 * MINUTE),
        JobDraft(2, "A", 4, predicted_service_ms=120 * MINUTE, progress_ms=20 * MINUTE),
        JobDraft(3, "A", 4, JobState.QUEUED, predicted_service_ms=120 * MINUTE),
        JobDraft(4, "B", 2, predicted_service_ms=60 * MINUTE, progress_ms=30 * MINUTE),
    ]
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=EVENT)
    _, ratios = POLICY._ratios(view, {"A": 8, "B": 8}, {})
    assert ratios == {"A": Fraction(22, 27), "B": Fraction(7, 6)}


def test_the_worst_off_tenant_resumes_first() -> None:
    drafts = [
        JobDraft(1, "A", 4, JobState.PAUSED, state_enter_ms=50 * MINUTE),
        JobDraft(2, "B", 4, JobState.PAUSED, state_enter_ms=50 * MINUTE, submit_ms=0),
        JobDraft(3, "B", 1, predicted_service_ms=MINUTE, progress_ms=0),
    ]
    view = cluster_view(TWO, drafts, now_ms=200 * MINUTE)
    # Both paused jobs: T_sh = 200 + 60 = 260 against 60, rho 13/3. B also has J3:
    # 200 + 1 = 201 against 1. B's ratio is higher, so J2 resumes before J1.
    assert POLICY.on_headroom(view, POLICY.init_state(TWO))[0] == [Resume(2), Resume(1)]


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
            view,
            tenants=tuple(reversed(view.tenants)),
            jobs=tuple(reversed(view.jobs)),
            allocations=tuple(reversed(view.allocations)),
            tenant_usage=tuple(reversed(view.tenant_usage)),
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
