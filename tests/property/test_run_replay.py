import pytest

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.fairdr import FairDR
from tests.unit.test_run_inputs import config, jobs


@pytest.mark.integration
def test_same_materialized_configuration_replays_records_observations_and_digest() -> None:
    inputs = build_engine_inputs(config(), jobs(), (CurtailmentEvent(1, 500, 1000, 4000, 3000),))
    first = engine.create_sim(inputs, FairDR(FairDRConfig()))
    second = engine.create_sim(inputs, FairDR(FairDRConfig()))
    engine.run_until(first, inputs.horizon_ms)
    engine.run_until(second, inputs.horizon_ms)
    assert engine.records(first) == engine.records(second)
    assert engine.observe_jobs(first) == engine.observe_jobs(second)
    assert engine.digest(first) == engine.digest(second)
    assert engine.digest(first).hex() == (
        "2fa6fb850ffd8b3ece3b27e01cec2d7938989add476696fa7080d58698ed0c9b"
    )
