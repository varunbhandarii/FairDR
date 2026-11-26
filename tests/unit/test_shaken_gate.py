"""The shaken-pair sign test: exact levels, Toy 1 statistics, validation and gate choice."""

from dataclasses import replace
from fractions import Fraction

import pytest

from fairdr.metrics.api import ShakeRecord
from fairdr.metrics.attribution import Window
from fairdr.metrics.forked import ForkedMetricsCalculator
from fairdr.metrics.placebo import shaken_tests, sign_test_p
from tests.unit.test_forked_metrics import PLACEBOS, ROWS, T1, TOY1
from tests.unit.test_metrics_core import TOY1_LOG, TOY1_OBSERVED, TOY1_REFERENCE

M = 60_000
WINDOWS = (Window(1, 40 * M, T1, False),)


def _shakes(tenant: str, job: int, values: list[int]) -> tuple[ShakeRecord, ...]:
    # Holds from the event's end (110 min) on the 5-minute grid.
    return tuple(
        ShakeRecord(1, tenant, k, job, (110 + 5 * k) * M, value) for k, value in enumerate(values)
    )


def test_the_exact_sign_test_levels() -> None:
    # 2 P(Bin(19, 1/2) >= 15) = 2 (3876 + 969 + 171 + 19 + 1) / 2^19 = 0.0192.
    assert sign_test_p(15, 19) == Fraction(2 * 5_036, 2**19)
    assert sign_test_p(14, 19) > Fraction(1, 20) >= sign_test_p(15, 19)
    assert sign_test_p(6, 6) == Fraction(1, 32) and sign_test_p(5, 5) == Fraction(1, 16)
    assert sign_test_p(0, 4) == 1
    with pytest.raises(ValueError):
        sign_test_p(5, 4)


def test_fifteen_of_nineteen_shared_signs_gate_in_and_fourteen_do_not() -> None:
    positive = [8_000] * 15 + [-8_000] * 4
    a, b = shaken_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, _shakes("B", 3, positive))
    assert (b.indirect_gpu_ms, b.shake_count, b.same_sign, b.testable, b.gated_in) == (
        1_440_000,
        19,
        15,
        True,
        True,
    )
    assert b.p_value == sign_test_p(15, 19)
    # A has no indirect harm and no shakes: nothing to test.
    assert (a.shake_count, a.p_value, a.testable, a.gated_in) == (0, None, False, False)
    (_, b) = shaken_tests(
        TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, _shakes("B", 3, [8_000] * 14 + [-8_000] * 5)
    )
    assert (b.same_sign, b.gated_in) == (14, False)
    # A zero shake does not share a positive sign.
    (_, b) = shaken_tests(
        TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, _shakes("B", 3, [8_000] * 14 + [0] * 5)
    )
    assert (b.same_sign, b.gated_in) == (14, False)


def test_fewer_shakes_use_the_exact_rule_at_the_same_level() -> None:
    (_, six) = shaken_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, _shakes("B", 3, [1] * 6))
    assert (six.testable, six.p_value, six.gated_in) == (True, Fraction(1, 32), True)
    (_, five) = shaken_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, _shakes("B", 3, [1] * 5))
    assert (five.testable, five.p_value, five.gated_in) == (False, Fraction(1, 16), False)


@pytest.mark.parametrize(
    "shakes",
    [
        _shakes("B", 3, [1, 2])[:1] * 2,  # a repeated branch
        (*_shakes("B", 3, [1]), replace(_shakes("B", 3, [1])[0], branch=1)),  # same pair
        (replace(_shakes("B", 3, [1])[0], held_job_id=1),),  # another tenant's job
        (replace(_shakes("B", 3, [1])[0], hold_start_ms=T1),),  # ends after the window
        (replace(_shakes("B", 3, [1])[0], indirect_gpu_ms=1.0),),  # not integer GPU-ms
        (replace(_shakes("B", 3, [1])[0], event_id=2),),  # unknown event
    ],
)
def test_inconsistent_shakes_are_rejected(shakes: tuple[ShakeRecord, ...]) -> None:
    with pytest.raises(ValueError):
        shaken_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, shakes)


def test_the_calculator_gates_with_the_shaken_test_by_default() -> None:
    calculator = ForkedMetricsCalculator(TOY1.jobs, TOY1.tenants, TOY1.events, TOY1.horizon_ms)
    shakes = _shakes("B", 3, [1_440_000] * 13)
    gated = calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, shakes)
    assert gated.gate == "shaken"
    assert gated.run.tenant_slowdown["B"] == Fraction(49, 40)
    # Without shakes nothing is testable under the shaken gate: J4 keeps 60 min, 47/40.
    plain = calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS)
    assert (plain.run.tenant_slowdown["B"], plain.gated_out_share) == (Fraction(47, 40), 1)
    # The floor gate still gates B in from the same placebos.
    floor = replace(calculator, gate="floor").evaluate(
        TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS
    )
    assert floor.run.tenant_slowdown["B"] == Fraction(49, 40)
    with pytest.raises(ValueError, match="Unknown gate"):
        replace(calculator, gate="both").evaluate(
            TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS
        )


def test_the_gate_none_gates_every_pair_in_without_a_test() -> None:
    calculator = ForkedMetricsCalculator(
        TOY1.jobs, TOY1.tenants, TOY1.events, TOY1.horizon_ms, gate="none"
    )
    # Without shakes or placebos G = 1 still, so J4 keeps its 3 min of indirect harm: 49/40.
    bare = calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, ())
    assert (bare.gate, bare.run.tenant_slowdown["B"], bare.gated_out_share) == (
        "none",
        Fraction(49, 40),
        0,
    )
    # Shakes that gate B's harm in make the shaken gate agree exactly; the tests are
    # reported unchanged whatever the gate.
    shakes = _shakes("B", 3, [1_440_000] * 13)
    shaken = replace(calculator, gate="shaken").evaluate(
        TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, shakes
    )
    ungated = calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, shakes)
    assert all(test.gated_in for test in shaken.shaken if test.indirect_gpu_ms)
    assert ungated.run == shaken.run
    assert (ungated.tests, ungated.shaken, ungated.dose) == (
        shaken.tests,
        shaken.shaken,
        shaken.dose,
    )
    # Shakes that do not gate it in leave the shaken gate below the ungated headline.
    split = _shakes("B", 3, [1_440_000] * 7 + [-1_440_000] * 6)
    assert replace(calculator, gate="shaken").evaluate(
        TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, split
    ).run.tenant_slowdown["B"] == Fraction(47, 40)
    assert (
        calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, split).run
        == ungated.run
    )


def test_input_shaking_moves_only_window_arrivals_and_gates_toy1() -> None:
    from dataclasses import replace as swap

    from fairdr.experiments.attribution import jittered_inputs, run_attribution
    from tests.fixtures.toys import toy1
    from tests.unit.test_forked_attribution import POLICIES, TOY_WINDOW_MS

    inputs = toy1()
    window = WINDOWS[0]
    # Every Toy 1 job arrives at 0, before the cut: nothing moves.
    assert jittered_inputs(inputs, window, 0, 3) == inputs
    late = swap(
        inputs, jobs=tuple(swap(job, submit_ms=job.submit_ms + 41 * M) for job in inputs.jobs)
    )
    moved = [
        sum(
            1
            for a, b in zip(late.jobs, jittered_inputs(late, window, 0, k).jobs, strict=True)
            if a != b
        )
        for k in range(40)
    ]
    assert any(moved) and max(moved) <= len(late.jobs)
    for k in range(40):
        for job in jittered_inputs(late, window, 0, k).jobs:
            assert window.cut_ms <= job.submit_ms < window.end_ms
    # Toy 1 with input shakes: each shake reproduces I(B) = 1,440,000 GPU-ms, 19 of 19.
    result = run_attribution(
        inputs,
        POLICIES["throughput-greedy"](),
        window_ms=TOY_WINDOW_MS,
        shakes=19,
        shake_kind="jitter",
        root_seed=0,
    )
    assert {(s.tenant, s.held_job_id, s.indirect_gpu_ms) for s in result.shakes} == {
        ("A", -1, 0),
        ("B", -1, 1_440_000),
    }
    plan = tuple(item.window for item in result.windows)
    a, b = shaken_tests(TOY1.jobs, TOY1.tenants, plan, result.attributions, result.shakes)
    assert (b.shake_count, b.same_sign, b.p_value, b.gated_in) == (19, 19, Fraction(2, 2**19), True)
    assert (a.p_value, a.gated_in) == (None, False)
