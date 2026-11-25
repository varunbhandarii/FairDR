"""R1, the exact search over notice-time pause sets, on the toys and small random instances.

The toy optima are derived by hand from the toy notes (internal/toy-instances.md) and the
arithmetic written beside each test, never from output of the code under test.
"""

from dataclasses import replace
from fractions import Fraction

import pytest
from hypothesis import given, settings

from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent
from fairdr.offline.objective import dominates, ranking_key, worst
from fairdr.offline.scripted import InstanceTooLargeError
from fairdr.offline.search import SearchLimits, evaluate_policy, search
from fairdr.policies.baselines import PerEventProportional, ThroughputGreedy
from tests.fixtures.offline_cases import POLICIES, SCORING, small_instances
from tests.fixtures.toys import MINUTE_MS, toy1, toy2, toy3

TOY_WINDOW_MS = 720 * MINUTE_MS
"""The toys' attribution window, as in the golden tests."""


def _values(*pairs: tuple[str, Fraction]) -> tuple[tuple[str, Fraction], ...]:
    return pairs


def test_toy1_irredundant_optimum_is_the_alternative_plan() -> None:
    # Shedding 1,152 W at 210 W per GPU: {J3} (1,680 W) and {J1, J2} (1,680 W) are the
    # irredundant sets; {J3} gives B 49/40 (toy notes), {J1, J2} gives A
    # (63/120 + 63/60) / 2 = 63/80 and B 0 (toy notes, "Alternative plan").
    result = search(toy1(), window_ms=TOY_WINDOW_MS, supersets=False, holds=False)

    assert result.leaves == 2
    assert result.best_forked is not None
    assert result.best_forked.plan == ((1, (1, 2), False),)
    assert result.best_forked.forked == _values(("A", Fraction(63, 80)), ("B", Fraction(0)))
    assert result.best_global == result.best_forked
    assert {leaf.plan for leaf in result.forked_front} == {
        ((1, (3,), False),),
        ((1, (1, 2), False),),
    }


def test_toy1_throughput_greedy_is_one_of_the_leaves() -> None:
    result = search(toy1(), window_ms=TOY_WINDOW_MS, supersets=False, holds=False)
    greedy = evaluate_policy(toy1(), ThroughputGreedy(SCORING), window_ms=TOY_WINDOW_MS)
    leaf = next(leaf for leaf in result.forked_front if leaf.plan == ((1, (3,), False),))

    assert leaf.forked == greedy.forked == _values(("A", Fraction(0)), ("B", Fraction(49, 40)))


def test_toy1_a_held_superset_beats_every_irredundant_plan() -> None:
    # {J1, J3} held to 110 frees enough power at 60 (J2 done) for B's queued J4 to run
    # during the cap: J4 finishes at 90 instead of 210 (AS -120/30 = -4), J3 at
    # 112 + 131 = 243 instead of 180 (AS 63/180), J1 is delayed 63 of 120 minutes.
    # So x_A = (63/120 + 0) / 2 = 21/80 and x_B = (63/180 - 4) / 2 = -73/40.
    result = search(toy1(), window_ms=TOY_WINDOW_MS)
    proportional = evaluate_policy(toy1(), PerEventProportional(SCORING), window_ms=TOY_WINDOW_MS)

    assert result.best_forked is not None
    assert result.best_forked.plan == ((1, (1, 3), True),)
    expected = _values(("A", Fraction(21, 80)), ("B", Fraction(-73, 40)))
    assert result.best_forked.forked == proportional.forked == expected
    assert result.leaves == 2 * 5


def test_toy2_optimum_pauses_the_smaller_job_twice() -> None:
    # Each event sheds one job for 60 minutes (no stall or restore). Pausing J2 (1,000
    # minutes) at two events and J1 (600 minutes) at one gives x_B = 120/1,000 = 3/25 and
    # x_A = 60/600 = 1/10, better than every listed policy (worst 1/5 at best). Three
    # orders tie; the search keeps the first in option order: J1, then J2 twice.
    result = search(toy2(), window_ms=TOY_WINDOW_MS, supersets=False, holds=False)

    assert result.leaves == 8
    assert result.best_forked is not None
    assert result.best_forked.plan == ((1, (1,), False), (2, (2,), False), (3, (2,), False))
    assert result.best_forked.forked == _values(("A", Fraction(1, 10)), ("B", Fraction(3, 25)))
    assert worst(result.best_forked.forked) == Fraction(3, 25)


def test_toy3_has_one_compliant_plan() -> None:
    # Every compliant plan contains J1 (toy notes); its headline is 131 minutes over a
    # 300-minute job, halved over A's two exposure jobs.
    result = search(toy3(), window_ms=TOY_WINDOW_MS, supersets=False, holds=False)

    assert result.leaves == 1
    assert result.best_forked is not None
    assert result.best_forked.plan == ((1, (1,), False), (2, (1,), False))
    assert result.best_forked.forked == _values(("A", Fraction(131, 600)), ("B", Fraction(0)))


@pytest.mark.parametrize("name", POLICIES)
@pytest.mark.parametrize("toy", [toy1, toy2, toy3], ids=["toy1", "toy2", "toy3"])
def test_no_policy_beats_the_search_on_the_toys(toy, name: str) -> None:
    result = search(toy(), window_ms=TOY_WINDOW_MS)
    outcome = evaluate_policy(toy(), POLICIES[name](), window_ms=TOY_WINDOW_MS)

    assert outcome.valid
    assert result.best_forked is not None
    assert ranking_key(result.best_forked.forked) <= ranking_key(outcome.forked)
    assert worst(result.best_forked.forked) <= worst(outcome.forked)


@settings(max_examples=30)
@given(inputs=small_instances())
def test_the_search_never_loses_to_throughput_greedy(inputs: EngineInputs) -> None:
    result = search(inputs, window_ms=300 * MINUTE_MS)
    greedy = evaluate_policy(inputs, ThroughputGreedy(SCORING), window_ms=300 * MINUTE_MS)

    if greedy.valid:
        assert result.best_forked is not None and result.best_global is not None
        assert ranking_key(result.best_forked.forked) <= ranking_key(greedy.forked)
        assert ranking_key(result.best_global.global_values) <= ranking_key(greedy.global_values)
    for front, values in (
        (result.forked_front, lambda leaf: leaf.forked),
        (result.global_front, lambda leaf: leaf.global_values),
    ):
        assert all(not dominates(values(left), values(right)) for left in front for right in front)
    assert result.leaves >= 1


def test_the_search_is_deterministic() -> None:
    first = search(toy2(), window_ms=TOY_WINDOW_MS)
    second = search(toy2(), window_ms=TOY_WINDOW_MS)

    assert replace(first, wall_time_ns=0) == replace(second, wall_time_ns=0)


def test_limits_reject_instead_of_truncating() -> None:
    inputs = toy2()
    extra = CurtailmentEvent(4, 400 * MINUTE_MS, 410 * MINUTE_MS, 470 * MINUTE_MS, 4_080)
    with pytest.raises(InstanceTooLargeError, match="events"):
        search(replace(inputs, events=(*inputs.events, extra)), window_ms=TOY_WINDOW_MS)
    with pytest.raises(InstanceTooLargeError, match="jobs"):
        search(toy1(), window_ms=TOY_WINDOW_MS, limits=SearchLimits(max_jobs=3))
    with pytest.raises(InstanceTooLargeError, match="candidates"):
        search(toy1(), window_ms=TOY_WINDOW_MS, limits=SearchLimits(max_candidates=2))
    with pytest.raises(InstanceTooLargeError, match="pause sets"):
        search(
            toy1(),
            window_ms=TOY_WINDOW_MS,
            supersets=True,
            limits=SearchLimits(max_options=4),
        )
    with pytest.raises(InstanceTooLargeError, match="leaves"):
        search(toy2(), window_ms=TOY_WINDOW_MS, limits=SearchLimits(max_leaves=7))
