"""The view builders agree with hand-computed draw and with the shared preview."""

from dataclasses import replace

import pytest
from hypothesis import given

from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState
from fairdr.policies.api import ClusterView
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from tests.fixtures.views import (
    ALLOCATED,
    JobDraft,
    check_view,
    cluster_view,
    cluster_views,
    pause_plan,
    tenants,
)

EVENT = CurtailmentEvent(1, 1_000, 2_000, 9_000, 2_500)


def _mixed() -> ClusterView:
    return cluster_view(
        tenants(("B", 1), ("A", 1)),
        (
            JobDraft(1, "A", 4),
            JobDraft(2, "A", 2, JobState.CHECKPOINTING),
            JobDraft(3, "B", 8, JobState.RESTORING, active_gpu_w=40),
            JobDraft(4, "B", 8, JobState.QUEUED),
        ),
        now_ms=1_500,
        event=EVENT,
    )


def test_tenants_are_numbered_in_utf8_order() -> None:
    specs = tenants(("a", 1), ("B", 2), ("A", 1))
    assert [(spec.tenant, spec.quota_gpus, spec.node_ids) for spec in specs] == [
        ("A", 8, (0,)),
        ("B", 16, (1, 2)),
        ("a", 8, (3,)),
    ]


def test_mixed_view_matches_hand_computed_draw() -> None:
    view = _mixed()
    # Node 0: host 560, J1 4 x 240 running, J2 2 x 60 checkpointing (reserves 2 x 240),
    # 2 x 30 empty. Node 1: host 560, J3 8 x 60 restoring, reserving max(40, 60) per GPU.
    assert [node.actual_power_w for node in view.nodes] == [1_700, 1_040]
    assert [node.reserved_power_w for node in view.nodes] == [2_060, 1_040]
    assert (view.power_w, view.reserved_power_w) == (2_740, 3_100)
    assert view.nodes[0].slot_job_ids == (1, 1, 1, 1, 2, 2, None, None)
    assert [job.freeable_w for job in view.jobs] == [840, 420, 240, 0]
    assert [entry.allocation for entry in view.allocations][3] == ()
    assert (view.announced_target_w, view.cap_w) == (2_500, None)
    assert view.jobs[1].checkpoint_end_ms == 1_500 + 3_600


def test_mixed_view_agrees_with_the_shared_preview() -> None:
    view = _mixed()
    assert projected_reserved_w(view, (), deadline_ms=2_000) == 3_100
    assert projected_reserved_w(view, (1, 3), deadline_ms=2_000) == 3_100 - 840 - 240
    for job in view.jobs[:3]:
        assert marginal_relief_w(view, (), job.job_id, deadline_ms=2_000) == job.freeable_w


def test_active_event_sets_the_cap_and_paused_jobs_get_its_cause() -> None:
    view = cluster_view(
        tenants(("A", 1)), (JobDraft(1, "A", 8, JobState.PAUSED),), now_ms=2_000, event=EVENT
    )
    assert (view.cap_w, view.announced_target_w) == (2_500, None)
    assert view.jobs[0].pause_cause_event_id == 1
    assert view.allocations[0].allocation == ()


def test_large_gang_takes_whole_nodes_plus_a_best_fit_remainder() -> None:
    view = cluster_view(
        tenants(("A", 3)), (JobDraft(1, "A", 3), JobDraft(2, "A", 10), JobDraft(3, "A", 5))
    )
    by_job = {entry.job_id: entry.allocation for entry in view.allocations}
    assert by_job[1] == tuple((0, slot) for slot in range(3))
    # Ten GPUs: the first fully free node (1) and two slots on the fullest node that fits.
    assert by_job[2] == (*((0, slot) for slot in range(3, 5)), *((1, slot) for slot in range(8)))
    assert by_job[3] == tuple((2, slot) for slot in range(5))


@pytest.mark.parametrize(
    ("drafts", "kwargs", "message"),
    [
        ((JobDraft(1, "A", 8), JobDraft(2, "A", 1)), {}, "does not fit"),
        ((JobDraft(1, "C"),), {}, "unknown tenant"),
        ((JobDraft(1, "A", state=JobState.QUEUED, allocation=((0, 0),)),), {}, "outside"),
        ((JobDraft(1, "A"), JobDraft(1, "B")), {}, "unique"),
        ((JobDraft(1, "A", state=JobState.QUEUED),), {"plans": "queued"}, "live gang"),
        ((JobDraft(1, "A"),), {"plans": "past"}, "already be checkpointing"),
        ((JobDraft(1, "A"),), {"now_ms": 9_000}, "outside its event"),
    ],
)
def test_inconsistent_inputs_are_rejected(
    drafts: tuple[JobDraft, ...], kwargs: dict[str, object], message: str
) -> None:
    plans = ()
    if "plans" in kwargs:
        begin = 1_200 if kwargs.pop("plans") == "past" else None
        plans = (pause_plan(1, EVENT, checkpoint_begin_ms=begin),)
    now = kwargs.get("now_ms", 1_500)
    assert isinstance(now, int)
    with pytest.raises(ValueError, match=message):
        cluster_view(tenants(("A", 1), ("B", 1)), drafts, now_ms=now, event=EVENT, plans=plans)


def test_a_job_that_finished_restoring_after_its_planned_begin_keeps_its_plan() -> None:
    # Restored at 1,300 after the planned checkpoint begin at 1,200: too late to start.
    plan = pause_plan(1, EVENT, checkpoint_begin_ms=1_200)
    late = JobDraft(1, "A", state_enter_ms=1_300)
    view = cluster_view(tenants(("A", 1)), (late,), now_ms=1_500, event=EVENT, plans=(plan,))
    assert view.pause_plans == (plan,)
    for entered in (1_199, 1_200):
        # A restore that ends exactly at the begin leaves the job RUNNING before the signal
        # checkpoint begins at that instant, so it would already be checkpointing.
        early = replace(late, state_enter_ms=entered)
        with pytest.raises(ValueError, match="already be checkpointing"):
            cluster_view(tenants(("A", 1)), (early,), now_ms=1_500, event=EVENT, plans=(plan,))


def test_an_event_without_lead_is_announced_at_its_start() -> None:
    event = CurtailmentEvent(1, 2_000, 2_000, 9_000, 2_500)
    for now, valid in ((2_000, True), (2_001, False)):
        view = cluster_view(tenants(("A", 1)), (JobDraft(1, "A"),), now_ms=now, event=event)
        announced = replace(view, cap_w=None, announced_target_w=2_500)
        if valid:
            check_view(announced)
        else:
            with pytest.raises(ValueError, match="announces"):
                check_view(announced)


def test_check_view_rejects_a_tampered_facility_draw() -> None:
    view = _mixed()
    with pytest.raises(ValueError, match="Facility reserved"):
        check_view(replace(view, reserved_power_w=view.reserved_power_w + 1))


def _deadline(view: ClusterView) -> int:
    event = view.active_event
    return view.now_ms if event is None else max(view.now_ms, event.start_ms)


@given(cluster_views())
def test_random_views_are_consistent_with_the_shared_preview(view: ClusterView) -> None:
    check_view(view)
    deadline = _deadline(view)
    jobs = {job.job_id: job for job in view.jobs}
    due = [plan.job_id for plan in view.pause_plans if plan.deadline_ms <= deadline]
    expected = view.reserved_power_w - sum(jobs[job_id].freeable_w for job_id in due)
    assert projected_reserved_w(view, (), deadline_ms=deadline) == expected
    for job in view.jobs:
        if job.state in ALLOCATED and job.job_id not in due:
            relief = marginal_relief_w(view, (), job.job_id, deadline_ms=deadline)
            assert relief == job.freeable_w


@given(cluster_views(status="notice"))
def test_notice_views_announce_and_plan_only_live_gangs(view: ClusterView) -> None:
    assert view.active_event is not None and view.cap_w is None
    assert view.announced_target_w == view.active_event.target_w
    states = {job.job_id: job.state for job in view.jobs}
    assert all(states[plan.job_id] in ALLOCATED for plan in view.pause_plans)


@given(cluster_views(status="active"))
def test_active_views_cap_without_plans(view: ClusterView) -> None:
    assert view.active_event is not None and view.cap_w == view.active_event.target_w
    assert view.pause_plans == ()


@given(cluster_views(status="none"))
def test_event_free_views_have_no_deferrals(view: ClusterView) -> None:
    assert view.active_event is None and view.cap_w is None
    assert all(job.state is not JobState.DEFERRED for job in view.jobs)
