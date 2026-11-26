"""Placebo tests, gating and gated run metrics on the hand-written Toy 1 run.

The attribution rows, placebo statistics and every expected value are the toy oracle's
(toy instances, Toy 1: attribution at T = 1,000, placebo floors, gate and metrics), worked
by hand; none is output of the code under test.
"""

import os
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

from fairdr.config import FairDRConfig
from fairdr.core.engine import create_sim, observe_jobs, records, run_until
from fairdr.metrics.api import AttributionRecord, PlaceboRecord, TenantMetrics
from fairdr.metrics.attribution import Window
from fairdr.metrics.core import jain
from fairdr.metrics.forked import ForkedMetrics, ForkedMetricsCalculator
from fairdr.metrics.placebo import (
    PooledRank,
    TenantTest,
    gated_delay_ms,
    gated_out_share,
    pooled_ranks,
    tenant_tests,
)
from fairdr.model.inputs import TenantSpec
from fairdr.policies.baselines import ThroughputGreedy
from tests.fixtures.toys import toy1
from tests.unit.test_metrics_core import TOY1_LOG, TOY1_OBSERVED, TOY1_REFERENCE

M = 60_000
TOY1 = toy1()
# The default window runs to the next notice or the horizon: Toy 1 has one event and
# H = 1,000 min. Every job finishes by 243 min, so the values equal those at T = 830.
T1 = 1_000 * M
WINDOWS = (Window(1, 40 * M, T1, False),)
TENANT = {1: "A", 2: "A", 3: "B", 4: "B"}

# Toy 1 attribution at T = 1,000 (minutes): A, Ddir, I per job.
ROWS = tuple(
    AttributionRecord(1, job_id, TENANT[job_id], T1, a * M, d * M, (a - d) * M, 0)
    for job_id, a, d in ((1, 0, 0), (2, 0, 0), (3, 63, 63), (4, 63, 60))
)
OFFSETS = tuple(range(0, 91, 5))
# B's only eligible job is J3: every hold delays J3 and J4 by 1 s, so Pi = 8 + 8 - 8 GPU-s.
B_PLACEBOS = tuple(PlaceboRecord(1, "B", k, 3, 8_000, o * M) for k, o in enumerate(OFFSETS))
# A holding J1 or J2 delays only the held job: Pi = 0.
A_PLACEBOS = tuple(PlaceboRecord(1, "A", k, 1 + k % 2, 0, o * M) for k, o in enumerate(OFFSETS))
PLACEBOS = A_PLACEBOS + B_PLACEBOS


def _calculator() -> ForkedMetricsCalculator:
    """The 1 s floor gate, which these Toy 1 placebo statistics test."""
    return ForkedMetricsCalculator(
        TOY1.jobs, TOY1.tenants, TOY1.events, TOY1.horizon_ms, gate="floor"
    )


def _evaluate(
    rows: tuple[AttributionRecord, ...] = ROWS,
    placebos: tuple[PlaceboRecord, ...] = PLACEBOS,
    calculator: ForkedMetricsCalculator | None = None,
) -> ForkedMetrics:
    return (calculator or _calculator()).evaluate(
        TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, rows, placebos
    )


def test_toy1_gates_in_b_indirect_harm_at_an_exact_five_percent_level() -> None:
    tests = tenant_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, PLACEBOS)
    assert tests == (
        TenantTest(1, "A", 0, 19, 0, Fraction(1), Fraction(1, 20), True, False),
        TenantTest(1, "B", 1_440_000, 19, 8_000, Fraction(1, 20), Fraction(1), True, True),
    )
    assert gated_delay_ms(TOY1.jobs, ROWS, tests) == {1: 0, 2: 0, 3: 63 * M, 4: 63 * M}
    assert pooled_ranks(tests) == (
        PooledRank("A", 1, Fraction(1, 20), Fraction(21, 40)),
        PooledRank("B", 1, Fraction(1), Fraction(21, 40)),
    )
    assert gated_out_share(tests) == 0


def test_toy1_gated_metrics_match_the_oracle() -> None:
    result = _evaluate()
    run = result.run
    assert run.attributed_slowdown == {1: 0, 2: 0, 3: Fraction(7, 20), 4: Fraction(21, 10)}
    assert run.tenant_slowdown == {"A": 0, "B": Fraction(49, 40)}
    assert (run.worst_tenant, run.worst_slowdown) == ("B", Fraction(49, 40))
    assert run.mean_slowdown == Fraction(49, 80)
    assert (run.jain, run.gini) == (Fraction(1, 2), Fraction(1))
    assert run.p95_slowdown == Fraction(21, 10)
    assert run.affected_share == Fraction(1, 2)
    assert run.p95_affected_slowdown == Fraction(21, 10)
    assert run.attributed_gpu_per_quota_ms == {"A": 0, "B": 126 * M}
    assert run.gq_jain == Fraction(1, 2)
    assert run.useful_ratio == 1
    assert run.wasted_gpu_hours == Fraction(2, 5)
    assert run.tenant_bsd_mean == {"A": 1, "B": Fraction(209, 40)}
    assert run.tenant_bsd_p95 == {"A": 1, "B": Fraction(91, 10)}
    rows = _calculator().summarize(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS)
    assert [(row.tenant, row.attributed_slowdown) for row in rows] == [
        ("A", 0),
        ("B", Fraction(49, 40)),
    ]


def test_too_few_placebos_are_not_testable_and_gate_out_indirect_harm() -> None:
    result = _evaluate(placebos=A_PLACEBOS + B_PLACEBOS[:1])
    b = result.tests[1]
    assert (b.placebo_count, b.floor_gpu_ms, b.p_value, b.testable, b.gated_in) == (
        1,
        8_000,
        Fraction(1, 2),
        False,
        False,
    )
    # J4 keeps its 60 min of direct delay only: AS = 60/30 = 2, x_B = (0.35 + 2) / 2.
    assert result.run.attributed_slowdown[4] == 2
    assert result.run.tenant_slowdown["B"] == Fraction(47, 40)
    assert result.gated_out_share == 1


def test_a_placebo_at_least_as_large_raises_the_p_value_and_the_floor() -> None:
    louder = replace(B_PLACEBOS[7], statistic_gpu_ms=-1_440_000)
    result = _evaluate(placebos=A_PLACEBOS + B_PLACEBOS[:7] + (louder,) + B_PLACEBOS[8:])
    b = result.tests[1]
    assert (b.floor_gpu_ms, b.p_value, b.percentile_rank, b.gated_in) == (
        1_440_000,
        Fraction(2, 20),
        Fraction(19, 20),
        False,
    )


def test_a_tenant_without_placebos_has_no_floor() -> None:
    (a, b) = tenant_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, B_PLACEBOS)
    assert (a.placebo_count, a.floor_gpu_ms, a.p_value, a.percentile_rank) == (0, None, None, None)
    assert (a.testable, a.gated_in) == (False, False)
    assert pooled_ranks((a, b))[0] == PooledRank("A", 0, None, None)


def test_an_empty_exposure_set_gives_zero_tenant_slowdown() -> None:
    tenants = (*TOY1.tenants, TenantSpec("C", 8, (2,)))
    calculator = replace(_calculator(), tenants=tenants)
    result = _evaluate(calculator=calculator)
    assert result.run.tenant_slowdown == {"A": 0, "B": Fraction(49, 40), "C": 0}
    assert result.run.mean_slowdown == Fraction(49, 120)
    assert result.run.tenant_bsd_mean["C"] is None
    assert result.tests[2] == TenantTest(1, "C", 0, 0, None, None, None, False, False)


def test_summarize_reports_zero_slowdown_for_a_tenant_without_exposure_jobs() -> None:
    tenants = (*TOY1.tenants, TenantSpec("C", 8, (2,)))
    calculator = replace(_calculator(), tenants=tenants)
    rows = calculator.summarize(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, ROWS, PLACEBOS)
    # Fair-share slowdown (toy instances, Toy 1): A's jobs meet their ideals (1); B's
    # J3 and J4 have 27/40 and 49/10, mean 223/80; C has no exposure job.
    assert rows == (
        TenantMetrics("A", 0, Fraction(1), Fraction(0), Fraction(1)),
        TenantMetrics("B", 59_040_000, Fraction(209, 40), Fraction(49, 40), Fraction(223, 80)),
        TenantMetrics("C", 0, None, Fraction(0), None),
    )


def test_summarize_with_an_empty_calendar_reports_zero_slowdown_for_every_tenant() -> None:
    # The zero-event run is its own reference: no windows, an empty exposure set.
    inputs = toy1(events=False)
    sim = run_until(create_sim(inputs, ThroughputGreedy(FairDRConfig())), inputs.horizon_ms)
    observed = observe_jobs(sim)
    calculator = replace(_calculator(), events=())
    rows = calculator.summarize(observed, records(sim), observed, (), ())
    assert rows == (
        TenantMetrics("A", 0, None, Fraction(0)),
        TenantMetrics("B", 0, None, Fraction(0)),
    )


@pytest.mark.parametrize(
    "placebos",
    [
        B_PLACEBOS + B_PLACEBOS[:1],  # a repeated branch
        (replace(B_PLACEBOS[0], held_job_id=1),),  # holds another tenant's job
        (replace(B_PLACEBOS[0], tenant="C"),),  # unknown tenant
        (replace(B_PLACEBOS[0], event_id=2),),  # unknown event
        # One (job, offset) pair in two branches is one placebo, not two.
        (B_PLACEBOS[0], replace(B_PLACEBOS[0], branch=1)),
        (replace(B_PLACEBOS[0], hold_offset_ms=-5 * M),),  # a negative offset
        (replace(B_PLACEBOS[0], hold_offset_ms=7 * M),),  # off the 5-minute grid
        (replace(B_PLACEBOS[0], hold_offset_ms=95 * M),),  # beyond 90 minutes
        (replace(B_PLACEBOS[0], hold_offset_ms=float(5 * M)),),  # not an integer
        (replace(B_PLACEBOS[0], statistic_gpu_ms=8_000.0),),  # not integer GPU-ms
    ],
)
def test_inconsistent_placebos_are_rejected(placebos: tuple[PlaceboRecord, ...]) -> None:
    with pytest.raises(ValueError):
        tenant_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, placebos)


def test_nineteen_copies_of_one_pair_are_not_nineteen_placebos() -> None:
    copies = tuple(replace(B_PLACEBOS[0], branch=k) for k in range(19))
    with pytest.raises(ValueError, match="Repeated placebo pair"):
        tenant_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, A_PLACEBOS + copies)
    # One job held at 19 distinct offsets is 19 distinct placebos.
    b = tenant_tests(TOY1.jobs, TOY1.tenants, WINDOWS, ROWS, A_PLACEBOS + B_PLACEBOS)[1]
    assert (b.placebo_count, b.testable, b.gated_in) == (19, True, True)


def test_a_hold_must_end_by_the_window_end() -> None:
    # With W = 0, Toy 1's window is [40, 110): 70 minutes, so 65 min fits and 70 min does not.
    # The T = 1,000 rows are relabelled only to reach the placebo checks.
    calculator = replace(_calculator(), window_ms=0)
    rows = tuple(replace(row, window_end_ms=110 * M) for row in ROWS)
    fits = (replace(B_PLACEBOS[0], hold_offset_ms=65 * M),)
    assert calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, rows, fits).tests[1] == (
        TenantTest(1, "B", 1_440_000, 1, 8_000, Fraction(1, 2), Fraction(1), False, False)
    )
    late = (replace(B_PLACEBOS[0], hold_offset_ms=70 * M),)
    with pytest.raises(ValueError, match="ends after the window"):
        calculator.evaluate(TOY1_REFERENCE, TOY1_LOG, TOY1_OBSERVED, rows, late)


@pytest.mark.parametrize(
    "rows",
    [
        ROWS[:3],  # J4's row is missing
        (*ROWS, ROWS[0]),  # a repeated row
        (*ROWS[:3], replace(ROWS[3], indirect_ms=0)),  # A != Ddir + I
        tuple(replace(row, window_end_ms=T1 - 1) for row in ROWS),  # another window
    ],
)
def test_inconsistent_attribution_rows_are_rejected(rows: tuple[AttributionRecord, ...]) -> None:
    with pytest.raises(ValueError):
        _evaluate(rows=rows)


def test_metrics_do_not_depend_on_input_order() -> None:
    expected = _evaluate()
    calculator = ForkedMetricsCalculator(
        TOY1.jobs[::-1], TOY1.tenants[::-1], TOY1.events, TOY1.horizon_ms, gate="floor"
    )
    shuffled = calculator.evaluate(
        TOY1_REFERENCE[::-1],
        TOY1_LOG,
        TOY1_OBSERVED[::-1],
        ROWS[::-1],
        PLACEBOS[::-1],
    )
    assert shuffled == expected


def test_metrics_do_not_depend_on_the_python_hash_seed() -> None:
    root = Path(__file__).resolve().parents[2]
    program = "from tests.unit.test_forked_metrics import _evaluate\nprint(repr(_evaluate()))\n"
    outputs = set()
    for hash_seed in ("1", "2"):
        environment = {
            **os.environ,
            "PYTHONHASHSEED": hash_seed,
            "PYTHONPATH": os.pathsep.join(
                [str(root), str(root / "src"), os.environ.get("PYTHONPATH", "")]
            ),
        }
        completed = subprocess.run(
            [sys.executable, "-c", program],
            capture_output=True,
            check=True,
            cwd=root,
            env=environment,
            text=True,
        )
        outputs.add(completed.stdout)
    assert len(outputs) == 1


def test_jain_is_undefined_for_a_zero_total_at_any_minimum() -> None:
    assert jain([Fraction(0), Fraction(0)], min_total=Fraction(0)) is None
    assert jain([Fraction(0), Fraction(5)], min_total=Fraction(0)) == Fraction(1, 2)
