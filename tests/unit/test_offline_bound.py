"""R2, the CP-SAT relaxation, must lower-bound R1 and every policy's global-delay M1.

The bound's validity does not depend on solving to optimality: the reported value is the
solver's proven objective bound, so it must hold whatever the status.
"""

from dataclasses import replace

import pytest
from hypothesis import given, settings

from fairdr.core.engine import EngineInputs
from fairdr.metrics.core import exposure_set
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.offline.bound import BoundResult, SolverSettings, lower_bound, placement_threshold
from fairdr.offline.objective import worst
from fairdr.offline.search import evaluate_policy, reference_observations, search
from fairdr.policies.baselines import ThroughputGreedy
from tests.fixtures.offline_cases import POLICIES, SCORING, small_instances
from tests.fixtures.toys import MINUTE_MS, toy1, toy2, toy3

TOY_WINDOW_MS = 720 * MINUTE_MS
FAST = SolverSettings(seed=0, workers=1, deterministic_time=5.0, wall_time_s=60.0, memory_mb=1_024)
"""Small instances need little search; the bound is valid at any limit."""


def _bound(
    inputs: EngineInputs, window_ms: int, *, resume_rule: bool = True, admission_rule: bool = False
) -> BoundResult:
    reference = reference_observations(inputs)
    exposure = exposure_set(
        inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=window_ms
    )
    return lower_bound(
        inputs,
        reference,
        exposure,
        time_unit_ms=MINUTE_MS,
        resume_rule=resume_rule,
        admission_rule=admission_rule,
        settings=FAST,
    )


def _overtake() -> EngineInputs:
    """One 8-GPU node: a 600-minute job P runs from 0, a 10-minute job Q arrives at 140.

    The cap over [70, 130) minutes leaves room for no running GPU, so P pauses. The engine
    resumes P at the cap's end, before Q arrives, so Q still waits for P.
    """
    base = toy1(events=False)
    tenant = TenantSpec("A", 8, (0,))
    jobs = (
        replace(base.jobs[0], job_id=1, gpus=8, service_ms=600 * MINUTE_MS,
                predicted_service_ms=600 * MINUTE_MS),
        replace(base.jobs[1], job_id=2, gpus=8, submit_ms=140 * MINUTE_MS,
                service_ms=10 * MINUTE_MS, predicted_service_ms=10 * MINUTE_MS),
    )  # fmt: skip
    event = CurtailmentEvent(1, 60 * MINUTE_MS, 70 * MINUTE_MS, 130 * MINUTE_MS, 1_000)
    return replace(
        base,
        jobs=jobs,
        tenants=(tenant,),
        nodes=base.nodes[:1],
        events=(event,),
        horizon_ms=1_000 * MINUTE_MS,
    )


@pytest.mark.parametrize("admission_rule", [False, True], ids=["resume", "resume+admission"])
@pytest.mark.parametrize("toy", [toy1, toy2, toy3], ids=["toy1", "toy2", "toy3"])
def test_the_bound_is_below_the_search_and_every_policy_on_the_toys(
    toy, admission_rule: bool
) -> None:
    inputs = toy()
    bound = _bound(inputs, TOY_WINDOW_MS, admission_rule=admission_rule)
    best = search(inputs, window_ms=TOY_WINDOW_MS)

    assert bound.lower_bound is not None
    assert best.best_global is not None
    assert bound.lower_bound <= worst(best.best_global.global_values)
    for make in POLICIES.values():
        outcome = evaluate_policy(inputs, make(), window_ms=TOY_WINDOW_MS)
        assert bound.lower_bound <= worst(outcome.global_values)


def test_toy3_bound_sees_the_forced_pauses() -> None:
    # Only J1 can shed the 2,940 W each cap needs, so J1 stops in both 60-minute caps in
    # every schedule: A's slowdown, and so the bound, is positive.
    bound = _bound(toy3(), TOY_WINDOW_MS)

    assert bound.status == "OPTIMAL"
    assert bound.lower_bound is not None and bound.lower_bound > 0


@settings(max_examples=15)
@given(inputs=small_instances())
def test_the_bound_never_exceeds_the_search_on_random_instances(inputs: EngineInputs) -> None:
    window_ms = 300 * MINUTE_MS
    bound = _bound(inputs, window_ms)
    tighter = _bound(inputs, window_ms, admission_rule=True)
    best = search(inputs, window_ms=window_ms)
    greedy = evaluate_policy(inputs, ThroughputGreedy(SCORING), window_ms=window_ms)

    if best.best_global is None:
        return
    for result in (bound, tighter):
        assert result.lower_bound is not None
        assert result.lower_bound <= worst(best.best_global.global_values)
        if greedy.valid:
            assert result.lower_bound <= worst(greedy.global_values)


def test_the_solve_and_its_lexicographic_stages_are_deterministic() -> None:
    # Toy 1's relaxation lets A run through the cap while B sheds both of its jobs, so
    # stage 1 leaves A at 0; stage 2 then minimizes the sum of both tenants' values.
    def run() -> BoundResult:
        inputs = toy1()
        reference = reference_observations(inputs)
        exposure = exposure_set(
            inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=TOY_WINDOW_MS
        )
        return lower_bound(
            inputs,
            reference,
            exposure,
            time_unit_ms=MINUTE_MS,
            settings=replace(FAST, lexicographic=True),
        )

    first, second = run(), run()
    assert [stage.stage for stage in first.stages] == [1, 2]

    def strip(result: BoundResult) -> BoundResult:
        stages = tuple(replace(stage, wall_time_s=0.0) for stage in result.stages)
        return replace(result, stages=stages, wall_time_ns=0)

    assert strip(first) == strip(second)


def test_an_unreachable_target_makes_the_relaxation_infeasible() -> None:
    inputs = toy1()
    event = replace(inputs.events[0], target_w=100)
    bound = _bound(replace(inputs, events=(event,)), TOY_WINDOW_MS)

    assert bound.status == "INFEASIBLE"
    assert bound.lower_bound is None


def test_placement_thresholds() -> None:
    # Up to 8 GPUs: every one of 20 nodes must hold more than 8 - g GPUs to block g.
    assert placement_threshold(1, 20, 8) == 159
    assert placement_threshold(8, 20, 8) == 19
    # Wider gangs need g // 8 untouched nodes and one more for a remainder.
    assert placement_threshold(128, 20, 8) == 4
    assert placement_threshold(12, 20, 8) == 18
    assert placement_threshold(128, 15, 8) == -1


def test_the_resume_rule_stops_a_queued_job_overtaking_a_paused_one() -> None:
    # Without the rule the relaxation keeps P paused, runs Q on arrival and resumes P
    # later, so Q finishes 460 minutes early (slowdown -46) and the bound goes negative.
    # In every run P resumes at the cap's end, so Q waits for P: R1's optimum is positive.
    inputs = _overtake()
    loose = _bound(inputs, TOY_WINDOW_MS, resume_rule=False)
    tight = _bound(inputs, TOY_WINDOW_MS)
    best = search(inputs, window_ms=TOY_WINDOW_MS)

    assert best.best_global is not None
    exact = worst(best.best_global.global_values)
    assert loose.lower_bound is not None and tight.lower_bound is not None
    assert tight.resume_constraints > 0
    assert loose.lower_bound < 0 < tight.lower_bound <= exact


def test_easy_backfill_turns_off_fifo_starts() -> None:
    inputs = replace(toy1(), dispatch="easy")
    reference = reference_observations(inputs)
    exposure = exposure_set(
        inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=TOY_WINDOW_MS
    )

    result = lower_bound(inputs, reference, exposure, time_unit_ms=MINUTE_MS, settings=FAST)
    assert not result.fifo_starts
    assert _bound(toy1(), TOY_WINDOW_MS).fifo_starts
    with pytest.raises(ValueError, match="FIFO"):
        lower_bound(
            inputs, reference, exposure, time_unit_ms=MINUTE_MS, fifo_starts=True, settings=FAST
        )


@pytest.mark.parametrize("deferred_backfill", ["blocked", "reserved"])
@settings(max_examples=10)
@given(inputs=small_instances())
def test_the_rules_hold_under_easy_backfill(inputs: EngineInputs, deferred_backfill: str) -> None:
    # Resumes are tried before any FIFO or backfill admission and backfill reserves no
    # slots (a deferred head's reservation only bounds when backfilled jobs must end), so
    # both rules stay valid; only FIFO first starts are dropped.
    inputs = replace(inputs, dispatch="easy", deferred_backfill=deferred_backfill)
    window_ms = 300 * MINUTE_MS
    best = search(inputs, window_ms=window_ms)
    if best.best_global is None:
        return
    for admission_rule in (False, True):
        result = _bound(inputs, window_ms, admission_rule=admission_rule)
        assert not result.fifo_starts
        assert result.lower_bound is not None
        assert result.lower_bound <= worst(best.best_global.global_values)
