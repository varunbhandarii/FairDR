from dataclasses import replace
from decimal import Decimal

from fairdr.config import FairDRConfig
from fairdr.model.records import JobState, PausePlanView
from fairdr.policies.api import CancelPause, CompletionObservation
from fairdr.policies.fairdr import FairDR
from tests.policy_cases import MINUTE, toy1, toy2, view
from tests.unit.test_fairdr_ledger import charge


def test_notice_re_prunes_original_plan_order_but_never_cancels_started_checkpoint() -> None:
    original = toy1()
    assert original.active_event is not None
    remaining = tuple(job for job in original.jobs if job.job_id != 2)
    current = view(remaining, original.tenants, original.active_event, now_ms=48 * MINUTE)
    plans = (
        PausePlanView(1, 1, 50 * MINUTE, 49 * MINUTE),
        PausePlanView(3, 1, 50 * MINUTE, 49 * MINUTE),
    )
    current = replace(current, pause_plans=plans)
    policy = FairDR(FairDRConfig())
    state = policy.init_state(current.tenants)
    assert policy.on_headroom(current, state)[0] == [CancelPause(3)]
    started_jobs = tuple(
        replace(job, state=JobState.CHECKPOINTING, checkpoint_end_ms=50 * MINUTE)
        if job.job_id in (1, 3)
        else job
        for job in remaining
    )
    started = view(started_jobs, current.tenants, original.active_event, now_ms=49 * MINUTE)
    started = replace(started, pause_plans=plans)
    assert policy.on_headroom(started, state)[0] == []


def test_window_updates_on_both_callbacks_and_fallback_recovers() -> None:
    value = toy1()
    assert value.active_event is not None
    bad = tuple(CompletionObservation(100 + i, "A", i, 200000, 100000) for i in range(8))
    policy = FairDR(FairDRConfig())
    _, state = policy.on_signal(
        replace(value, new_completions=bad), value.active_event, policy.init_state(value.tenants)
    )
    assert state.prediction_fallback
    good = tuple(CompletionObservation(200 + i, "A", 100 + i, 100000, 100000) for i in range(32))
    _, recovered = policy.on_headroom(replace(value, new_completions=good), state)
    assert not recovered.prediction_fallback
    assert len(recovered.completions) == 32
    assert state.completions == bad


def test_fractional_eta_matches_published_second_event_score() -> None:
    value = toy2()
    policy = FairDR(FairDRConfig(eta=Decimal("0.1")))
    state = policy.on_charge(
        charge(1, 1, "A", "pause", 60 * MINUTE, 120 * MINUTE, 16), policy.init_state(value.tenants)
    )
    from fairdr.policies.common import greedy_score, rank_key

    score = greedy_score(
        value.jobs[0],
        value,
        3360,
        weight=policy._weights(state)["A"],
        deadline_ms=60 * MINUTE,
        config=policy.config,
        fallback=False,
    )
    assert rank_key(score, value.jobs[0])[0].copy_negate() == Decimal("30104.2042506496097361175")
