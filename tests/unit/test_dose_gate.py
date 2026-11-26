"""The dose-matched floor: matched doses, Toy 1 hand values, validation and the gate option.

Toy 1 by hand: B's jobs have direct times of 63 min (J3) and 60 min (J4) at the event, so
B's matched dose is 61.5 min = 3,690,000 ms; A has no direct time and no dose. In the
counterfactual J3 runs from 0 to 180 min with J4 queued behind it, so J3 is B's only
eligible job at every offset from 0 to 90 min. A hold of J3 for the dose delays J3 and
J4 by 61.5 min each: Pi = 8 x 3,690,000 x (1 + 1 - 1) = 29,520,000 GPU-ms for all 19
placebos. I(B) = 8 x 3 min = 1,440,000 GPU-ms is below that floor, so the dose-matched
floor gates B out while the 1 s floor (8,000 GPU-ms) gates it in.
"""

from dataclasses import replace
from fractions import Fraction

import pytest

from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.api import DosePlaceboRecord
from fairdr.metrics.forked import ForkedMetricsCalculator
from fairdr.metrics.placebo import dose_tests, matched_hold_ms
from tests.fixtures.toys import toy1
from tests.unit.test_forked_attribution import POLICIES, TOY_WINDOW_MS
from tests.unit.test_forked_metrics import PLACEBOS, ROWS, TOY1, WINDOWS
from tests.unit.test_metrics_core import TOY1_LOG, TOY1_OBSERVED, TOY1_REFERENCE

M = 60_000
DOSE_MS = 3_690_000
OFFSETS = tuple(range(0, 91, 5))
B_DOSE = tuple(
    DosePlaceboRecord(1, "B", k, 3, 29_520_000, o * M, DOSE_MS) for k, o in enumerate(OFFSETS)
)


def test_the_matched_dose_is_the_rounded_mean_of_positive_direct_times() -> None:
    assert matched_hold_ms([63 * M, 60 * M, 0, -5]) == DOSE_MS
    # Halves round up; the dose is never below the 1 s hold.
    assert matched_hold_ms([3_000_001, 3_000_002]) == 3_000_002
    assert matched_hold_ms([3, 4]) == 1_000
    assert matched_hold_ms([0, -1_000]) is None
    assert matched_hold_ms([]) is None


def test_toy1_dose_floor_gates_b_out() -> None:
    a, b = dose_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, B_DOSE)
    assert (a.hold_ms, a.placebo_count, a.floor_gpu_ms, a.testable, a.gated_in) == (
        None,
        0,
        None,
        False,
        False,
    )
    assert (b.indirect_gpu_ms, b.hold_ms, b.placebo_count, b.floor_gpu_ms) == (
        1_440_000,
        DOSE_MS,
        19,
        29_520_000,
    )
    # Every placebo is at least |I|: p = (1 + 19) / 20.
    assert (b.p_value, b.testable, b.gated_in) == (Fraction(1), True, False)
    # Eighteen placebos are not enough to test.
    (_, short) = dose_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, B_DOSE[:18])
    assert (short.testable, short.gated_in) == (False, False)


@pytest.mark.parametrize(
    "placebos",
    [
        (replace(B_DOSE[0], hold_ms=DOSE_MS + 1),),  # not the matched dose
        (replace(B_DOSE[0], tenant="A", held_job_id=1),),  # A has no dose
        (replace(B_DOSE[0], held_job_id=1),),  # another tenant's job
        (replace(B_DOSE[0], hold_offset_ms=7 * M),),  # off the 5-minute grid
        (replace(B_DOSE[0], hold_offset_ms=95 * M),),  # after 90 minutes
        B_DOSE[:1] * 2,  # a repeated branch
        (B_DOSE[0], replace(B_DOSE[0], branch=1)),  # the same pair twice
        (replace(B_DOSE[0], statistic_gpu_ms=1.0),),  # not integer GPU-ms
        (replace(B_DOSE[0], event_id=2),),  # unknown event
    ],
)
def test_inconsistent_dose_placebos_are_rejected(placebos: tuple[DosePlaceboRecord, ...]) -> None:
    with pytest.raises(ValueError):
        dose_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, placebos)


def test_a_dose_hold_must_end_by_the_window_end() -> None:
    short = (replace(WINDOWS[0], end_ms=140 * M),)
    rows = tuple(replace(row, window_end_ms=140 * M) for row in ROWS)
    # The window is 100 min long: a 61.5 min dose from 40 min ends at 101.5 min.
    with pytest.raises(ValueError, match="outside its window"):
        dose_tests(
            TOY1.jobs, TOY1.tenants, short, rows, (replace(B_DOSE[0], hold_offset_ms=40 * M),)
        )
    (_, b) = dose_tests(TOY1.jobs, TOY1.tenants, short, rows, (B_DOSE[0],))
    assert b.placebo_count == 1


def test_the_dose_gate_is_selectable_and_removes_b_indirect_harm() -> None:
    calculator = ForkedMetricsCalculator(
        TOY1.jobs, TOY1.tenants, TOY1.events, TOY1.horizon_ms, gate="dose"
    )
    dose = calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, (), B_DOSE)
    # J4 keeps only its 60 min of direct time: x_B = 47/40 instead of 49/40.
    assert (dose.gate, dose.run.tenant_slowdown["B"], dose.gated_out_share) == (
        "dose",
        Fraction(47, 40),
        1,
    )
    floor = replace(calculator, gate="floor").evaluate(
        TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS, (), B_DOSE
    )
    assert (floor.run.tenant_slowdown["B"], floor.gated_out_share) == (Fraction(49, 40), 0)
    # The dose test is reported whatever the gate.
    assert floor.dose == dose.dose and floor.dose[1].floor_gpu_ms == 29_520_000


def test_the_runner_produces_the_hand_dose_placebos_on_toy1() -> None:
    result = run_attribution(
        toy1(),
        POLICIES["throughput-greedy"](),
        window_ms=TOY_WINDOW_MS,
        dose_placebos=19,
        root_seed=0,
    )
    assert result.dose_k == 19
    assert result.dose_placebos == B_DOSE
    plan = tuple(item.window for item in result.windows)
    (_, b) = dose_tests(TOY1.jobs, TOY1.tenants, plan, result.attributions, result.dose_placebos)
    assert (b.floor_gpu_ms, b.gated_in) == (29_520_000, False)
    with pytest.raises(ValueError, match="dose placebo count"):
        run_attribution(toy1(), POLICIES["throughput-greedy"](), dose_placebos=20, root_seed=0)
    with pytest.raises(ValueError, match="root seed"):
        run_attribution(toy1(), POLICIES["throughput-greedy"](), dose_placebos=1)
