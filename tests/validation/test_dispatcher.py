"""The independent dispatcher reproduces the engine's zero-event starts and finishes."""

from dataclasses import replace

import pytest
from hypothesis import given

from fairdr.core.engine import EngineInputs, observe_jobs
from tests.validation.dispatcher import replay
from tests.validation.scenarios import Shape, instances, run


@pytest.mark.parametrize("name", ["throughput-greedy", "fairdr"])
@given(inputs=instances(Shape(max_jobs=16, periodic=True, drain=True)))
def test_independent_fifo_dispatcher_matches_zero_event_runs(
    inputs: EngineInputs, name: str
) -> None:
    quiet = replace(inputs, events=())
    observed = {o.job_id: o for o in observe_jobs(run(quiet, name))}
    mine = replay(quiet.jobs, quiet.tenants, quiet.nodes, quiet.horizon_ms)
    assert mine.start_ms == {job_id: o.first_start_ms for job_id, o in observed.items()}
    assert mine.finish_ms == {job_id: o.finish_ms for job_id, o in observed.items()}


def test_easy_waits_for_the_engine_rules() -> None:
    with pytest.raises(NotImplementedError):
        replay((), (), (), 1, dispatch="easy")
    with pytest.raises(ValueError, match="Unknown dispatch"):
        replay((), (), (), 1, dispatch="lifo")
