"""Common random numbers and conservation for the forked attribution on random workloads.

A null fork reproduces the main run; a counterfactual shares the curtailed run's history
up to its fork; two identical forks agree; the cuts leave the curtailed run unchanged; and
direct time plus residuals never count a job's ledger time twice, including back-to-back
events and pauses that outlast their window.
"""

from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.attribution import ledger_time_ms, windows
from fairdr.metrics.core import all_charges
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import MINUTE_MS
from tests.property.test_identity_runs import workloads

SCORING = FairDRConfig(eta=Decimal(1))
POLICIES: dict[str, Callable[[], CurtailmentPolicy[Any]]] = {
    "fairdr": lambda: FairDR(SCORING),
    "throughput-greedy": lambda: ThroughputGreedy(SCORING),
}
WINDOW_MS = 300 * MINUTE_MS


@st.composite
def curtailed(draw: st.DrawFn) -> EngineInputs:
    """A random workload with one to three disjoint events whose caps often bind."""
    inputs = draw(workloads())
    events: list[CurtailmentEvent] = []
    time = draw(st.integers(0, 60))
    for event_id in range(1, draw(st.integers(1, 3)) + 1):
        notice = time
        start = notice + draw(st.integers(0, 20))
        end = start + draw(st.integers(1, 90))
        target = draw(st.integers(0, 6_000))
        events.append(
            CurtailmentEvent(
                event_id, notice * MINUTE_MS, start * MINUTE_MS, end * MINUTE_MS, target
            )
        )
        # A gap of 0 puts the next notice on this event's end (back-to-back events).
        time = end + draw(st.one_of(st.just(0), st.integers(0, 120)))
    return replace(inputs, events=tuple(events))


@pytest.mark.parametrize("name", POLICIES)
@given(inputs=curtailed())
def test_cuts_and_forks_share_random_numbers_with_the_main_run(
    inputs: EngineInputs, name: str
) -> None:
    result = run_attribution(inputs, POLICIES[name](), window_ms=WINDOW_MS)

    # Observation neutrality: the cut run equals one uninterrupted run.
    plain = engine.run_until(engine.create_sim(inputs, POLICIES[name]()), inputs.horizon_ms)
    assert result.final_digest == engine.digest(plain)
    assert result.records == engine.records(plain)
    assert result.observations == engine.observe_jobs(plain)

    for window in windows(inputs.events, inputs.horizon_ms, WINDOW_MS):
        sim = engine.run_until(engine.create_sim(inputs, POLICIES[name]()), window.cut_ms)
        snap = engine.snapshot(sim)
        prefix = engine.records(sim)
        at_cut = engine.observe_jobs(sim)

        # A null fork reproduces the main run's final digest.
        null = engine.run_until(engine.fork(snap), inputs.horizon_ms)
        assert engine.digest(null) == result.final_digest

        # The counterfactual is the curtailed run up to the fork, and is deterministic.
        first = engine.fork(snap, drop_event=window.event_id)
        assert engine.records(first) == prefix
        assert engine.observe_jobs(first) == at_cut
        engine.run_until(first, window.end_ms)
        second = engine.run_until(engine.fork(snap, drop_event=window.event_id), window.end_ms)
        assert engine.digest(first) == engine.digest(second)
        assert engine.observe_jobs(first) == engine.observe_jobs(second)
        assert engine.records(first).transitions[: len(prefix.transitions)] == prefix.transitions
        assert not any(
            charge.cause_event_id == window.event_id for charge in engine.records(first).charges
        )


@pytest.mark.parametrize("name", POLICIES)
@given(
    inputs=curtailed(),
    # Short windows leave pauses running past T_e, often into the next event's window.
    window_ms=st.sampled_from((0, 30 * MINUTE_MS, WINDOW_MS)),
)
def test_direct_time_and_residuals_never_count_ledger_time_twice(
    inputs: EngineInputs, name: str, window_ms: int
) -> None:
    result = run_attribution(inputs, POLICIES[name](), window_ms=window_ms)
    charges = all_charges(result.records, result.observations)
    ledger: dict[int, int] = {}
    for charge in charges:
        ledger[charge.job_id] = ledger.get(charge.job_id, 0) + charge.duration_ms
    counted: dict[int, int] = {}
    for item in result.windows:
        window = item.window
        in_window = ledger_time_ms(charges, window.cut_ms, window.end_ms)
        rows = [record for record in result.attributions if record.event_id == window.event_id]
        for record in rows:
            assert record.indirect_ms == record.attributed_ms - record.direct_ms
            assert record.residual_ms >= 0
            # Netting the counterfactual can only lower the curtailed in-window ledger.
            assert record.direct_ms <= in_window.get(record.job_id, 0)
            counted[record.job_id] = (
                counted.get(record.job_id, 0) + record.direct_ms + record.residual_ms
            )
    assert all(total <= ledger.get(job_id, 0) for job_id, total in counted.items())


@pytest.mark.parametrize("name", POLICIES)
@given(inputs=curtailed())
def test_an_event_that_never_binds_attributes_nothing(inputs: EngineInputs, name: str) -> None:
    unbound = replace(inputs, events=tuple(replace(e, target_w=10**9) for e in inputs.events))
    result = run_attribution(unbound, POLICIES[name](), window_ms=WINDOW_MS)
    assert result.records.charges == ()
    assert all(
        (r.attributed_ms, r.direct_ms, r.indirect_ms) == (0, 0, 0) for r in result.attributions
    )
    assert all(item.after_window_gpu_ms == 0 for item in result.windows)


@pytest.mark.parametrize("name", POLICIES)
@given(inputs=workloads())
def test_an_empty_calendar_has_no_windows(inputs: EngineInputs, name: str) -> None:
    result = run_attribution(inputs, POLICIES[name](), window_ms=WINDOW_MS)
    assert (result.windows, result.attributions) == ((), ())
