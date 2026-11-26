"""The independent dispatcher reproduces the engine's zero-event starts and finishes."""

from dataclasses import replace

import hypothesis
import pytest
from hypothesis import given

from fairdr.core.engine import EngineInputs, observe_jobs
from fairdr.model.inputs import JobSpec
from tests.validation.dispatcher import backfill_bound, corrected_ms, progress_ms, replay
from tests.validation.scenarios import (
    DISPATCHES,
    MINUTE,
    Shape,
    instances,
    run,
    with_dispatch,
)


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", ["throughput-greedy", "fairdr"])
@given(data=instances(Shape(max_jobs=16, periodic=True, drain=True)))
def test_independent_dispatcher_matches_zero_event_runs(
    data: EngineInputs, name: str, dispatch: str
) -> None:
    # Without events no head is ever deferred, so both EASY rules replay as plain EASY.
    quiet = replace(with_dispatch(data, dispatch), events=())
    observed = {o.job_id: o for o in observe_jobs(run(quiet, name))}
    mine = replay(quiet.jobs, quiet.tenants, quiet.nodes, quiet.horizon_ms, dispatch=quiet.dispatch)
    assert mine.start_ms == {job_id: o.first_start_ms for job_id, o in observed.items()}
    assert mine.finish_ms == {job_id: o.finish_ms for job_id, o in observed.items()}
    if quiet.dispatch == "easy":
        fifo = replay(quiet.jobs, quiet.tenants, quiet.nodes, quiet.horizon_ms)
        hypothesis.event("backfill moved a start" if fifo != mine else "same as FIFO")


def test_estimate_correction_and_progress_follow_the_specification() -> None:
    # Within its estimate a job keeps it; past it, the estimate doubles until it exceeds the
    # work done, capped at the 14-day limit; past the limit the job is expected to end now.
    assert corrected_ms(100, 40) == 100
    assert corrected_ms(100, 100) == 200
    assert corrected_ms(100, 250) == 400
    assert corrected_ms(10**9, 1_300_000_000) == 1_300_000_000
    assert corrected_ms(10**9, 1_100_000_000) == 1_209_600_000
    job = JobSpec(1, "A", "u", 0, 35 * MINUTE, 35 * MINUTE, 1, 1, 10 * MINUTE, MINUTE, 0, 800, 0)
    assert progress_ms(job, 0, 10 * MINUTE) == (10 * MINUTE, 11 * MINUTE)  # stall begins
    assert progress_ms(job, 0, 11 * MINUTE) == (10 * MINUTE, None)  # stall has ended
    assert progress_ms(job, 0, 34 * MINUTE) == (31 * MINUTE, None)  # after the third stall


def test_the_backfill_bound_leaves_time_to_wake_the_reserved_off_nodes() -> None:
    # A job on the reserved nodes ends by the reserved start, or by the wake time earlier
    # when the head must wake one of them once the rest of its gang is free.
    assert backfill_bound(500, {0, 1}, set(), 300) == 500
    assert backfill_bound(500, {0, 1}, {2}, 300) == 500
    assert backfill_bound(500, {0, 1}, {1, 2}, 300) == 200


def test_unknown_dispatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown dispatch"):
        replay((), (), (), 1, dispatch="lifo")
