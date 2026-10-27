from dataclasses import replace
from decimal import Decimal, localcontext
from typing import Any

import pytest

from fairdr.config import FairDRConfig
from fairdr.model.records import JobState, PausePlanView
from fairdr.policies.api import CompletionObservation
from fairdr.policies.common import (
    greedy_score,
    marginal_relief_w,
    prediction_fallback,
    projected_reserved_w,
    prune,
    rank_key,
    resume_order,
    select_greedy,
    update_observations,
)
from tests.policy_cases import MINUTE, toy1, toy2


@pytest.mark.parametrize(
    "job_id,expected",
    [
        (1, "674.698795180722891566265"),
        (2, "474.576271186440677966102"),
        (3, "938.547486033519553072626"),
    ],
)
def test_toy1_scores_at_24_digits(job_id: int, expected: str) -> None:
    value = toy1()
    candidate = next(job for job in value.jobs if job.job_id == job_id)
    score = greedy_score(
        candidate,
        value,
        candidate.freeable_w,
        weight=Decimal(1),
        deadline_ms=50 * MINUTE,
        config=FairDRConfig(),
        fallback=False,
    )
    assert rank_key(score, candidate)[0].copy_negate() == Decimal(expected)


@pytest.mark.parametrize(
    "weight,expected",
    [
        (Decimal(1), "33600"),
        (Decimal(3), "11200"),
        (Decimal(2), "16800"),
    ],
)
def test_toy2_exact_integer_scores(weight: Decimal, expected: str) -> None:
    value = toy2()
    assert greedy_score(
        value.jobs[0],
        value,
        3360,
        weight=weight,
        deadline_ms=60 * MINUTE,
        config=FairDRConfig(),
        fallback=False,
    ) == Decimal(expected)


def test_preview_uses_reservations_counts_plans_once_and_ignores_future_plans() -> None:
    value = toy1()
    value = replace(value, pause_plans=(PausePlanView(3, 1, 50 * MINUTE, 49 * MINUTE),))
    assert projected_reserved_w(value, (), deadline_ms=50 * MINUTE) == 2160
    assert projected_reserved_w(value, (3,), deadline_ms=50 * MINUTE) == 2160
    assert projected_reserved_w(value, (), deadline_ms=48 * MINUTE) == 3840
    assert marginal_relief_w(value, (), 3, deadline_ms=50 * MINUTE) == 0
    with pytest.raises(NotImplementedError, match="draining"):
        projected_reserved_w(replace(value, drain_empty_nodes=True), (), deadline_ms=50 * MINUTE)


def test_checkpoint_actual_draw_does_not_replace_running_reservations() -> None:
    value = toy1()
    checkpointing = replace(
        value.jobs[2], state=JobState.CHECKPOINTING, checkpoint_end_ms=50 * MINUTE
    )
    value = replace(value, jobs=(*value.jobs[:2], checkpointing, value.jobs[3]), power_w=2160)
    assert projected_reserved_w(value, (), deadline_ms=50 * MINUTE) == 3840
    assert projected_reserved_w(value, (3,), deadline_ms=50 * MINUTE) == 2160


def test_greedy_selection_prune_and_queue_aware_negative_case() -> None:
    value = toy1()
    kwargs: dict[str, Any] = dict(
        target_w=2688,
        deadline_ms=50 * MINUTE,
        weights={"A": Decimal(1), "B": Decimal(1)},
        candidates=(3, 2, 1),
        fallback=False,
    )
    assert select_greedy(value, config=FairDRConfig(), **kwargs) == (3,)
    assert select_greedy(value, config=FairDRConfig(queue_aware=True), **kwargs) == (1, 2)
    assert prune(value, (1, 3), target_w=2688, deadline_ms=50 * MINUTE) == (3,)
    assert prune(value, (1, 2), target_w=2688, deadline_ms=50 * MINUTE) == (1, 2)


def test_infeasible_target_returns_available_victims_without_faking_relief() -> None:
    value = toy2()
    selected = select_greedy(
        value,
        target_w=0,
        deadline_ms=60 * MINUTE,
        weights={"A": Decimal(1), "B": Decimal(1)},
        candidates=(1, 2),
        config=FairDRConfig(),
        fallback=False,
    )
    assert selected == (1, 2)
    assert projected_reserved_w(value, selected, deadline_ms=60 * MINUTE) == 720


def test_decimal_rank_and_score_ignore_ambient_precision() -> None:
    value = toy1()
    with localcontext() as context:
        context.prec = 4
        score = greedy_score(
            value.jobs[0],
            value,
            840,
            weight=Decimal(1),
            deadline_ms=50 * MINUTE,
            config=FairDRConfig(),
            fallback=False,
        )
        assert rank_key(score, value.jobs[0])[0] == Decimal("-674.698795180722891566265")
        assert context.prec == 4


def test_fallback_ignores_runtime_and_queue_aware_prediction_terms() -> None:
    value = toy1()
    candidate = replace(value.jobs[0], predicted_service_ms=1, est_remaining_ms=0)
    expected = Decimal(840) / Decimal(4 * 63 * MINUTE)
    score = greedy_score(
        candidate,
        value,
        840,
        weight=Decimal(1),
        deadline_ms=50 * MINUTE,
        config=FairDRConfig(queue_aware=True),
        fallback=True,
    )
    with localcontext() as context:
        context.prec = 24
        assert +score == +expected


def test_window_deduplicates_validates_and_evicts_in_completion_order() -> None:
    a = CompletionObservation(1, "A", 1, 125000, 100000)
    b = CompletionObservation(2, "B", 1, 125000, 100000)
    c = CompletionObservation(3, "A", 2, 125000, 100000)
    assert update_observations((a, b), (a, c), size=2) == (b, c)
    with pytest.raises(ValueError, match="Conflicting"):
        update_observations((a,), (replace(a, observed_service_ms=1),), size=32)


def test_fallback_has_strict_exact_threshold_and_minimum_samples() -> None:
    window = tuple(CompletionObservation(i, "A", i, 125000, 100000) for i in range(8))
    config = FairDRConfig()
    assert not prediction_fallback(window, config)
    assert prediction_fallback(
        (*window[:-1], replace(window[-1], predicted_service_ms=125001)), config
    )
    assert not prediction_fallback(window[:-1], config)


def test_resume_excludes_unaudited_plans_and_sorts_by_weight_age_and_id() -> None:
    value = toy1()
    jobs = tuple(
        replace(job, state=JobState.PAUSED, pause_cause_event_id=1) for job in value.jobs[:3]
    )
    value = replace(value, jobs=jobs, pause_plans=(PausePlanView(1, 1, 50 * MINUTE, None),))
    assert resume_order(value, weights={"A": Decimal(1), "B": Decimal(3)}) == (3, 2)
    assert resume_order(value, weights={"A": Decimal(1), "B": Decimal(1)}) == (2, 3)


def test_preview_exclusion_with_explicit_selection_precedence() -> None:
    value = toy1()
    value = replace(value, pause_plans=(PausePlanView(3, 1, 50 * MINUTE, 49 * MINUTE),))
    assert (
        projected_reserved_w(value, (), deadline_ms=50 * MINUTE, exclude_plan_job_ids=(3,)) == 3840
    )
    assert (
        projected_reserved_w(value, (3,), deadline_ms=50 * MINUTE, exclude_plan_job_ids=(3,))
        == 2160
    )


@pytest.mark.parametrize(
    "state,end,delay,overhead",
    [
        (JobState.RUNNING, None, 63, 3),
        (JobState.CHECKPOINTING, 48, 63, 3),
        (JobState.CHECKPOINTING, 49, 63, 2),
        (JobState.CHECKPOINTING, 50, 62, 2),
        (JobState.CHECKPOINTING, 51, 67, 7),
        (JobState.RESTORING, None, 62, 2),
    ],
)
def test_checkpoint_reuse_boundaries_and_restoring_victim_estimate(
    state: JobState,
    end: int | None,
    delay: int,
    overhead: int,
) -> None:
    value = toy1()
    candidate = replace(
        value.jobs[0],
        state=state,
        checkpoint_end_ms=None if end is None else end * MINUTE,
        since_ckpt_ms=5 * MINUTE,
    )
    score = greedy_score(
        candidate,
        value,
        840,
        weight=Decimal(1),
        deadline_ms=50 * MINUTE,
        config=FairDRConfig(),
        fallback=False,
    )
    with localcontext() as context:
        context.prec = 50
        expected = Decimal(840) / (Decimal(delay) / 120 + Decimal(4 * overhead * MINUTE) / 1000000)
        assert score == expected


def test_zero_cost_infinity_breaks_ties_by_relief_before_tenant() -> None:
    value = toy1()
    value = replace(
        value,
        now_ms=110 * MINUTE,
        jobs=tuple(replace(job, ckpt_stall_ms=0, restore_ms=0) for job in value.jobs),
    )
    selected = select_greedy(
        value,
        target_w=3000,
        deadline_ms=110 * MINUTE,
        weights={"A": Decimal(1), "B": Decimal(1)},
        candidates=(1, 3),
        config=FairDRConfig(),
        fallback=False,
    )
    assert selected == (3,)
