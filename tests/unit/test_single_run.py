import hashlib
import subprocess
from dataclasses import replace
from typing import Any

import pytest

from fairdr.config import WorkloadConfig
from fairdr.experiments import single
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import SimRecords
from tests.unit.test_run_inputs import config, jobs


def test_driver_binds_effective_calendar_provenance_and_half_open_horizon(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, Any]] = []
    sim = object()
    record_bundle = SimRecords((), (), ())
    monkeypatch.setattr(single, "_provenance", lambda value: ("a" * 40, b"lock", b"slice"))
    monkeypatch.setattr(single, "_validate_slice", lambda raw, materialized, value: None)
    monkeypatch.setattr(single, "_validate_predictions", lambda raw, materialized, value: None)

    def create(inputs: Any, policy: Any) -> object:
        calls.append(("create", inputs.events))
        assert policy.name == "fairdr"
        return sim

    monkeypatch.setattr(single.engine, "create_sim", create)
    monkeypatch.setattr(single.engine, "run_until", lambda state, end: calls.append(("until", end)))
    monkeypatch.setattr(single.engine, "records", lambda state: record_bundle)
    monkeypatch.setattr(single.engine, "observe_jobs", lambda state: ())
    monkeypatch.setattr(single.engine, "digest", lambda state: b"x" * 32)
    event = CurtailmentEvent(1, 100, 200, 300, 0)
    result = single.run(config(), jobs(), (event,))
    assert calls == [("create", (event,)), ("until", 10000)]
    assert result.identity.inputs_sha256 == hashlib.sha256(b"slice").hexdigest()
    assert result.config.events[0].target_w == 0
    assert result.final_digest == b"x" * 32
    assert result.records is record_bundle
    assert result.wall_time_ns >= 0


def test_slice_validation_binds_jobs_to_hashed_source_rows() -> None:
    raw = (
        b"job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
        b"1,A,user,0,10000,4,2,running,COMPLETED\n"
        b"2,B,user,1,10000,8,1,queued,COMPLETED\n"
    )
    single._validate_slice(raw, jobs(), config())
    with pytest.raises(ValueError, match="slice"):
        single._validate_slice(raw, (replace(jobs()[0], service_ms=999), jobs()[1]), config())
    with pytest.raises(ValueError, match="slice"):
        single._validate_slice(raw, jobs()[:1], config())


def test_provenance_rejects_dirty_checkout_before_reading_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pathlib import Path

    root = Path(single.__file__).resolve().parents[3]

    def git(command: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        output = str(root) if command[1] == "rev-parse" else " M src/fairdr/config.py"
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(single.subprocess, "run", git)
    with pytest.raises(ValueError, match="dirty"):
        single._provenance(config())


SLICE = (
    b"job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
    b"1,A,user,0,10000,4,2,true,COMPLETED\n"
    b"2,B,user,1,10000,8,1,true,CANCELLED\n"
)


def test_predictions_must_match_the_configured_workload_scenario(tmp_path: Any) -> None:
    from fairdr.workload.adapter import HeliosSliceAdapter

    path = tmp_path / "slice.csv"
    path.write_bytes(SLICE)
    early = config(workload={"early_termination": True})
    materialized = HeliosSliceAdapter.for_config(early).load(path, root_seed=0)
    single._validate_slice(SLICE, materialized, early)
    single._validate_predictions(SLICE, materialized, early)
    assert materialized[1].predicted_service_ms != materialized[1].service_ms
    with pytest.raises(ValueError, match="workload scenario"):
        single._validate_predictions(SLICE, materialized, config())
    with pytest.raises(ValueError, match="workload scenario"):
        single._validate_predictions(
            SLICE, materialized, config(root_seed=1, workload=early.workload)
        )
    exact = HeliosSliceAdapter.for_config(config()).load(path, root_seed=0)
    with pytest.raises(ValueError, match="workload scenario"):
        single._validate_predictions(SLICE, exact, early)
    assert early.workload == WorkloadConfig(early_termination=True)
