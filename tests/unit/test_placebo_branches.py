"""Placebo pairs, branches and floors on the toys, and multi-hold equivalence.

Expected pair counts, statistics and floors are worked by hand from the toy instances:
in a cap-free window a 1 s hold delays the held job, and anything queued behind it in
its tenant, by 1 s and nothing else.
"""

from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import AttributionResult, draw_pairs, run_attribution
from fairdr.metrics.attribution import projected_completion, windows
from fairdr.metrics.placebo import HOLD_MS, tenant_tests
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import Perturbation
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import MINUTE_MS, toy1, toy2, toy3
from tests.property.test_identity_runs import workloads

TOY_WINDOW_MS = 720 * MINUTE_MS


def _scoring(eta: str) -> FairDRConfig:
    return FairDRConfig(
        eta=Decimal(eta), lambda_per_gpu_ms=Decimal("0.000001"), slowdown_floor_ms=10_000
    )


def _run(
    inputs: EngineInputs, policy: CurtailmentPolicy[Any], window_ms: int = TOY_WINDOW_MS
) -> AttributionResult:
    return run_attribution(inputs, policy, window_ms=window_ms, placebos=19, root_seed=0)


def test_pairs_follow_the_pinned_placebo_pick_vector() -> None:
    # rng-determinism test vector: (0, placebo.pick, e3:vcKeu:k0, 0) gives index 0 of 5.
    pairs = [(9, 0), (4, 5), (4, 0), (7, 10), (8, 0)]
    assert draw_pairs(pairs, 1, root_seed=0, event_id=3, tenant="vcKeu") == ((4, 0),)


def test_pairs_are_drawn_without_replacement_and_all_taken_when_few() -> None:
    pairs = [(job_id, offset) for job_id in range(1, 6) for offset in range(0, 91, 5)]
    drawn = draw_pairs(pairs, 19, root_seed=4, event_id=2, tenant="B")
    assert len(drawn) == len(set(drawn)) == 19 and set(drawn) <= set(pairs)
    assert drawn == draw_pairs(pairs[::-1], 19, root_seed=4, event_id=2, tenant="B")
    assert drawn != draw_pairs(pairs, 19, root_seed=5, event_id=2, tenant="B")
    assert draw_pairs(pairs[:19], 19, root_seed=4, event_id=2, tenant="B") == tuple(
        sorted(pairs[:19])
    )
    with pytest.raises(ValueError):
        draw_pairs([(1, 0), (1, 0)], 19, root_seed=0, event_id=1, tenant="B")


def test_toy1_floors_match_the_oracle() -> None:
    inputs = toy1()
    result = _run(inputs, ThroughputGreedy(_scoring("0")))
    # A: J1 runs to 120 (offsets 0-75), J2 to 60 (0-15); B: J3 runs past 130 (0-90).
    assert result.windows[0].eligible_pairs == (("A", 16 + 4), ("B", 19))
    assert len(result.windows[0].placebo_digests) == 19
    statistics = {(p.tenant, p.statistic_gpu_ms) for p in result.placebos}
    assert statistics == {("A", 0), ("B", 8 * 1_000 + 8 * 1_000 - 8 * 1_000)}
    a, b = tenant_tests(
        inputs.jobs,
        inputs.tenants,
        [w.window for w in result.windows],
        result.attributions,
        result.placebos,
    )
    assert (a.floor_gpu_ms, a.placebo_count, a.gated_in) == (0, 19, False)
    assert (b.floor_gpu_ms, b.placebo_count, b.gated_in) == (8_000, 19, True)


def test_toy2_every_tenant_has_nineteen_zero_placebos_per_event() -> None:
    result = _run(toy2(), FairDR(_scoring("1")))
    assert [item.eligible_pairs for item in result.windows] == [(("A", 19), ("B", 19))] * 3
    assert {p.statistic_gpu_ms for p in result.placebos} == {0}
    assert len(result.placebos) == 3 * 2 * 19


def test_toy3_short_window_and_restoring_job_limit_the_pairs() -> None:
    inputs = toy3()
    result = _run(inputs, ThroughputGreedy(_scoring("0")))
    # E1 window [50, 121): offsets 0-70. E2 at 121: J1 restores until 124, so not at 0.
    assert [item.eligible_pairs for item in result.windows] == [
        (("A", 15 + 15), ("B", 15)),
        (("A", 18 + 19), ("B", 19)),
    ]
    tests = tenant_tests(
        inputs.jobs,
        inputs.tenants,
        [w.window for w in result.windows],
        result.attributions,
        result.placebos,
    )
    assert [(t.event_id, t.tenant, t.placebo_count, t.testable) for t in tests] == [
        (1, "A", 19, True),
        (1, "B", 15, False),
        (2, "A", 19, True),
        (2, "B", 19, True),
    ]
    assert all(t.floor_gpu_ms == 0 and not t.gated_in for t in tests)


def _single_hold_statistic(
    inputs: EngineInputs,
    policy: CurtailmentPolicy[Any],
    window_ms: int,
    event_id: int,
    job_id: int,
    offset_ms: int,
) -> int:
    """The tenant statistic of one job held alone, from a fresh run of its own."""
    window = next(
        w for w in windows(inputs.events, inputs.horizon_ms, window_ms) if w.event_id == event_id
    )
    sim = engine.run_until(engine.create_sim(inputs, policy), window.cut_ms)
    snap = engine.snapshot(sim)
    base = engine.run_until(engine.fork(snap, drop_event=event_id), window.end_ms)
    hold = Perturbation((job_id,), HOLD_MS, "execution_hold", start_offsets_ms=(offset_ms,))
    held = engine.run_until(engine.fork(snap, drop_event=event_id, perturb=hold), window.end_ms)
    specs = {job.job_id: job for job in inputs.jobs}
    tenant = specs[job_id].tenant
    before = {o.job_id: o for o in engine.observe_jobs(base)}
    after = {o.job_id: o for o in engine.observe_jobs(held)}
    total = 0
    for job in inputs.jobs:
        if job.tenant == tenant and job.submit_ms < window.end_ms:
            total += job.gpus * (
                projected_completion(job, after[job.job_id], window.end_ms)
                - projected_completion(job, before[job.job_id], window.end_ms)
            )
    return total - specs[job_id].gpus * HOLD_MS


@st.composite
def curtailed(draw: st.DrawFn) -> EngineInputs:
    inputs = draw(workloads())
    notice = draw(st.integers(0, 60))
    start = notice + draw(st.integers(0, 20))
    end = start + draw(st.integers(1, 60))
    event = CurtailmentEvent(
        1, notice * MINUTE_MS, start * MINUTE_MS, end * MINUTE_MS, draw(st.integers(0, 6_000))
    )
    return replace(inputs, events=(event,))


@given(inputs=curtailed())
def test_a_multi_hold_branch_equals_its_single_hold_branches(inputs: EngineInputs) -> None:
    window_ms = 300 * MINUTE_MS
    result = _run(inputs, FairDR(_scoring("1")), window_ms)
    for placebo in result.placebos[:6]:
        single = _single_hold_statistic(
            inputs,
            FairDR(_scoring("1")),
            window_ms,
            placebo.event_id,
            placebo.held_job_id,
            placebo.hold_offset_ms,
        )
        assert placebo.statistic_gpu_ms == single


@given(inputs=curtailed())
def test_placebos_leave_the_attribution_and_the_counterfactual_unchanged(
    inputs: EngineInputs,
) -> None:
    # The counterfactual branch is stepped through the placebo offsets before it is read.
    window_ms = 300 * MINUTE_MS
    plain = run_attribution(inputs, FairDR(_scoring("1")), window_ms=window_ms)
    with_placebos = _run(inputs, FairDR(_scoring("1")), window_ms)
    assert with_placebos.attributions == plain.attributions
    assert [w.counterfactual_digest for w in with_placebos.windows] == [
        w.counterfactual_digest for w in plain.windows
    ]
    assert [w.after_window_gpu_ms for w in with_placebos.windows] == [
        w.after_window_gpu_ms for w in plain.windows
    ]
    assert with_placebos.final_digest == plain.final_digest


def test_placebos_need_the_run_seed_and_at_most_nineteen_branches() -> None:
    inputs = toy1()
    with pytest.raises(ValueError, match="root seed"):
        run_attribution(inputs, ThroughputGreedy(_scoring("0")), placebos=19)
    with pytest.raises(ValueError, match="from 0 to 19"):
        run_attribution(inputs, ThroughputGreedy(_scoring("0")), placebos=20, root_seed=0)
    run_attribution(inputs, ThroughputGreedy(_scoring("0")), window_ms=TOY_WINDOW_MS)
