"""Throughput-greedy selections, resumes, fallback window and charge validation."""

from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobState
from fairdr.policies.api import Action, CancelPause, CompletionObservation, Pause, Resume
from fairdr.policies.baselines import GreedyState, TenantQuota, ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.views import JobDraft, cluster_view, pause_plan, tenants
from tests.policy_cases import MINUTE, toy1, toy2
from tests.unit.test_fairdr_ledger import charge

POLICY = ThroughputGreedy(FairDRConfig())
EVENT = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)


def _fresh(specs: tuple[TenantSpec, ...]) -> GreedyState:
    return POLICY.init_state(specs)


def test_name_and_initial_state() -> None:
    assert POLICY.name == "throughput-greedy"
    assert _fresh(tenants(("A", 1))) == GreedyState((TenantQuota("A", 8),), None, (), False)


@pytest.mark.parametrize(
    "specs",
    [(), (TenantSpec("A", 8, (0,)), TenantSpec("A", 8, (1,))), (TenantSpec("A", 0, ()),)],
)
def test_init_state_rejects_what_fairdr_rejects(specs: tuple[TenantSpec, ...]) -> None:
    with pytest.raises(ValueError):
        POLICY.init_state(specs)
    with pytest.raises(ValueError):
        FairDR(FairDRConfig(eta=Decimal(0))).init_state(specs)


def test_toy1_pauses_j3_at_notice() -> None:
    value = toy1()
    assert value.active_event is not None
    actions, _ = POLICY.on_signal(value, value.active_event, _fresh(value.tenants))
    assert actions == [Pause(3)]


def test_toy2_pauses_j1_at_every_event() -> None:
    value = toy2()
    assert value.active_event is not None
    state = _fresh(value.tenants)
    for record_id in (1, 2):
        actions, state = POLICY.on_signal(value, value.active_event, state)
        assert actions == [Pause(1)]
        # Carries no debt: a full-event pause charge on A changes nothing next time.
        state = POLICY.on_charge(
            charge(record_id, 1, "A", "pause", 60 * MINUTE, 120 * MINUTE, 16), state
        )
    assert state.last_charge_record_id == 2


def _twins(first: str, second: str, *, ids: tuple[int, int] = (1, 2)) -> list[Action]:
    """Two identical 8-GPU jobs; shedding either one alone meets the target."""
    specs = tenants((first, 1), (second, 1)) if first != second else tenants((first, 2))
    drafts = (JobDraft(ids[0], first, 8), JobDraft(ids[1], second, 8))
    probe = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=probe.reserved_power_w - 1)
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=event)
    return POLICY.on_signal(view, event, _fresh(specs))[0]


def test_equal_ranks_go_to_the_lower_tenant_in_utf8_byte_order() -> None:
    # "B" (0x42) sorts before "a" (0x61) by bytes, though not case-insensitively.
    assert _twins("a", "B", ids=(1, 2)) == [Pause(2)]
    assert _twins("B", "a", ids=(1, 2)) == [Pause(1)]


def test_equal_ranks_in_one_tenant_go_to_the_lower_job_id() -> None:
    assert _twins("A", "A", ids=(7, 3)) == [Pause(3)]


def test_infeasible_target_returns_every_positive_relief_candidate() -> None:
    specs = tenants(("A", 1), ("B", 1))
    drafts = (
        JobDraft(1, "A", 4),
        JobDraft(2, "A", 4, JobState.RESTORING),
        JobDraft(3, "B", 8, JobState.CHECKPOINTING),
        JobDraft(4, "B", 8, JobState.QUEUED),
    )
    view = cluster_view(specs, drafts, now_ms=40 * MINUTE, event=EVENT)
    actions, _ = POLICY.on_signal(view, EVENT, _fresh(specs))
    assert sorted(action.job_id for action in actions) == [1, 2, 3]
    assert all(isinstance(action, Pause) for action in actions)


def test_over_cap_headroom_returns_only_pauses_at_now() -> None:
    specs = tenants(("A", 1))
    drafts = (JobDraft(1, "A", 4), JobDraft(2, "A", 4, JobState.PAUSED, state_enter_ms=1))
    active = cluster_view(specs, drafts, now_ms=60 * MINUTE, event=EVENT)
    event = replace(EVENT, target_w=active.reserved_power_w - 1)
    view = cluster_view(specs, drafts, now_ms=60 * MINUTE, event=event)
    actions, _ = POLICY.on_headroom(view, _fresh(specs))
    assert actions == [Pause(1)]


def test_compliant_headroom_resumes_by_entry_time_then_tenant_bytes_then_job_id() -> None:
    specs = tenants(("a", 1), ("B", 1))
    drafts = (
        JobDraft(5, "a", 1, JobState.PAUSED, state_enter_ms=10),
        JobDraft(6, "B", 1, JobState.PAUSED, state_enter_ms=10),
        JobDraft(2, "a", 1, JobState.PAUSED, state_enter_ms=10),
        JobDraft(9, "B", 1, JobState.PAUSED, state_enter_ms=5),
        JobDraft(1, "a", 1),
    )
    for event in (None, replace(EVENT, target_w=10**9)):
        now = 60 * MINUTE if event is not None else 200 * MINUTE
        view = cluster_view(specs, drafts, now_ms=now, event=event)
        actions, _ = POLICY.on_headroom(view, _fresh(specs))
        assert actions == [Resume(9), Resume(6), Resume(2), Resume(5)]


def test_headroom_withdraws_a_plan_a_completion_made_unnecessary() -> None:
    specs = tenants(("A", 1), ("B", 1))
    drafts = (JobDraft(1, "A", 4), JobDraft(3, "B", 8, ckpt_stall_ms=MINUTE))
    probe = cluster_view(specs, drafts, now_ms=45 * MINUTE, event=EVENT)
    # The target needs nothing shed now that a job of A has finished.
    event = replace(EVENT, target_w=probe.reserved_power_w)
    plan = pause_plan(3, event, checkpoint_begin_ms=49 * MINUTE)
    view = cluster_view(specs, drafts, now_ms=45 * MINUTE, event=event, plans=(plan,))
    actions, _ = POLICY.on_headroom(view, _fresh(specs))
    assert actions == [CancelPause(3)]
    started = cluster_view(
        specs,
        (JobDraft(1, "A", 4), JobDraft(3, "B", 8, JobState.CHECKPOINTING, ckpt_stall_ms=MINUTE)),
        now_ms=49 * MINUTE,
        event=event,
        plans=(plan,),
    )
    assert POLICY.on_headroom(started, _fresh(specs))[0] == []


def test_window_updates_in_both_callbacks_and_drives_fallback() -> None:
    value = toy1()
    assert value.active_event is not None
    bad = tuple(CompletionObservation(100 + i, "A", i, 200_000, 100_000) for i in range(8))
    _, state = POLICY.on_signal(
        replace(value, new_completions=bad[:7]), value.active_event, _fresh(value.tenants)
    )
    assert not state.prediction_fallback and len(state.completions) == 7
    _, state = POLICY.on_headroom(replace(value, new_completions=bad[7:]), state)
    assert state.prediction_fallback and state.completions == bad
    good = tuple(CompletionObservation(200 + i, "B", 100 + i, 100_000, 100_000) for i in range(32))
    _, state = POLICY.on_headroom(replace(value, new_completions=good), state)
    assert not state.prediction_fallback and state.completions == good


def _invalid_charges() -> list[DirectCharge]:
    valid = charge(5, 1, "A", "pause", 0, 10, 2)
    return [
        replace(valid, record_id=4),
        replace(valid, record_id=-1),
        replace(valid, gpus=0, gpu_ms=0),
        replace(valid, gpu_ms=21),
        replace(valid, kind="hold"),
        replace(valid, interval_end_ms=11),
        replace(valid, kind="rollback"),
        replace(valid, duration_ms=True, gpu_ms=2),
    ]


@pytest.mark.parametrize("record", _invalid_charges())
def test_invalid_charges_fail_as_they_fail_for_fairdr(record: Any) -> None:
    specs = tenants(("A", 1))
    state = POLICY.on_charge(charge(4, 1, "A", "pause", 0, 10, 2), _fresh(specs))
    fairdr = FairDR(FairDRConfig(eta=Decimal(0)))
    ledger = fairdr.on_charge(charge(4, 1, "A", "pause", 0, 10, 2), fairdr.init_state(specs))
    with pytest.raises(ValueError):
        fairdr.on_charge(record, ledger)
    with pytest.raises(ValueError):
        POLICY.on_charge(record, state)


def test_valid_charges_only_advance_the_cursor() -> None:
    state = _fresh(tenants(("A", 1)))
    state = POLICY.on_charge(charge(3, 1, "A", "rollback", 7, 7, 2, 5), state)
    state = POLICY.on_charge(charge(8, 1, "A", "restore", 7, 9, 2), state)
    assert state == GreedyState((TenantQuota("A", 8),), 8, (), False)
