"""R2, the CP-SAT relaxation, must lower-bound R1 and every policy's global-delay M1.

The bound's validity does not depend on solving to optimality: the reported value is the
solver's proven objective bound, so it must hold whatever the status.
"""

from dataclasses import replace

import pytest
from hypothesis import given, settings

from fairdr.core.engine import EngineInputs
from fairdr.metrics.core import exposure_set
from fairdr.offline.bound import BoundResult, SolverSettings, lower_bound
from fairdr.offline.objective import worst
from fairdr.offline.search import evaluate_policy, reference_observations, search
from fairdr.policies.baselines import ThroughputGreedy
from tests.fixtures.offline_cases import POLICIES, SCORING, small_instances
from tests.fixtures.toys import MINUTE_MS, toy1, toy2, toy3

TOY_WINDOW_MS = 720 * MINUTE_MS
FAST = SolverSettings(seed=0, workers=1, deterministic_time=5.0, wall_time_s=60.0, memory_mb=1_024)
"""Small instances need little search; the bound is valid at any limit."""


def _bound(inputs: EngineInputs, window_ms: int) -> BoundResult:
    reference = reference_observations(inputs)
    exposure = exposure_set(
        inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=window_ms
    )
    return lower_bound(inputs, reference, exposure, time_unit_ms=MINUTE_MS, settings=FAST)


@pytest.mark.parametrize("toy", [toy1, toy2, toy3], ids=["toy1", "toy2", "toy3"])
def test_the_bound_is_below_the_search_and_every_policy_on_the_toys(toy) -> None:
    inputs = toy()
    bound = _bound(inputs, TOY_WINDOW_MS)
    best = search(inputs, window_ms=TOY_WINDOW_MS, supersets=True, holds=True)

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
    best = search(inputs, window_ms=window_ms)
    greedy = evaluate_policy(inputs, ThroughputGreedy(SCORING), window_ms=window_ms)

    if best.best_global is None:
        return
    assert bound.lower_bound is not None
    assert bound.lower_bound <= worst(best.best_global.global_values)
    if greedy.valid:
        assert bound.lower_bound <= worst(greedy.global_values)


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
