import json
from pathlib import Path

import pytest

from fairdr.metrics.stored import load_run, load_runs
from fairdr.model.records import (
    DirectCharge,
    JobObservation,
    JobState,
    TransitionKind,
    TransitionReason,
)

TRANSITIONS = (
    "record_id,time_ms,kind,event_seq,job_id,tenant,node_id,cause_event_id,state_before,"
    "state_after,reason,allocation_before,allocation_after,power_before_w,power_after_w,cap_w,"
    "progress_before_ms,progress_after_ms,saved_progress_ms\n"
    '0,0,job_state,0,3,B,,,queued,running,admitted,[],"[[1,0],[1,1]]",480,900,,0,0,0\n'
    "1,2400000,cap,1,,,,1,,,event_announced,[],[],900,900,,,,\n"
)
CHARGES = (
    "record_id,cause_event_id,job_id,tenant,kind,interval_start_ms,interval_end_ms,"
    "duration_ms,gpus,gpu_ms\n"
    "2,1,3,B,pause,3000000,3600000,600000,2,1200000\n"
)
VIOLATIONS = (
    "record_id,cause_event_id,start_ms,end_ms,target_w,max_actual_w,max_excess_w,excess_mj\n"
)
OBSERVATIONS = (
    "job_id,tenant,gpus,state,progress_ms,executed_ms,rollback_ms,first_start_ms,finish_ms,"
    "pending_charges\n"
    '3,B,2,paused,10,12,2,0,,"[{""cause_event_id"":1,""duration_ms"":5,""gpu_ms"":10,'
    '""gpus"":2,""interval_end_ms"":3600005,""interval_start_ms"":3600000,""job_id"":3,'
    '""kind"":""pause"",""record_id"":-1,""tenant"":""B""}]"\n'
)


def _write(folder: Path, **overrides: str) -> Path:
    folder.mkdir()
    files = {
        "transitions.csv": TRANSITIONS,
        "charges.csv": CHARGES,
        "violations.csv": VIOLATIONS,
        "observations.csv": OBSERVATIONS,
    }
    files.update(overrides)
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8", newline="")
    manifest = {
        "configuration": {"root_seed": 4, "policy": {"name": "fairdr"}},
        "identity": {"inputs_sha256": "ab" * 32},
        "cap_violation_count": 0,
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_a_stored_run_reads_back_into_engine_records(tmp_path: Path) -> None:
    run = load_run(_write(tmp_path / "run"))
    first, second = run.records.transitions
    assert (first.kind, first.reason, first.state_after) == (
        TransitionKind.JOB_STATE,
        TransitionReason.ADMITTED,
        JobState.RUNNING,
    )
    assert (first.allocation_after, first.node_id, first.cap_w) == (((1, 0), (1, 1)), None, None)
    assert (second.job_id, second.state_before, second.cause_event_id) == (None, None, 1)
    assert run.records.charges == (
        DirectCharge(2, 1, 3, "B", "pause", 3_000_000, 3_600_000, 600_000, 2, 1_200_000),
    )
    assert run.records.violations == ()
    assert run.observations == (
        JobObservation(
            3,
            "B",
            2,
            JobState.PAUSED,
            10,
            12,
            2,
            0,
            None,
            (DirectCharge(-1, 1, 3, "B", "pause", 3_600_000, 3_600_005, 5, 2, 10),),
        ),
    )
    assert (run.root_seed, run.policy, run.inputs_sha256) == (4, "fairdr", "ab" * 32)


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("charges.csv", CHARGES.replace("record_id,", "id,"), "unexpected columns"),
        ("charges.csv", CHARGES.replace(",1200000", ",1.2e6"), "Expected an integer"),
        ("charges.csv", CHARGES.replace(",1200000", ""), "expected 10 cells"),
        ("transitions.csv", TRANSITIONS.replace("admitted", "started"), "transitions.csv:2"),
        ("observations.csv", OBSERVATIONS.replace('""gpus"":2,', ""), "pending charge"),
    ],
)
def test_malformed_exports_raise(tmp_path: Path, name: str, text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_run(_write(tmp_path / "run", **{name: text}))


def test_violation_count_must_match_the_manifest(tmp_path: Path) -> None:
    folder = _write(tmp_path / "run")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["cap_violation_count"] = 1
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="violation count"):
        load_run(folder)


def test_load_runs_skips_staging_folders(tmp_path: Path) -> None:
    _write(tmp_path / "b")
    _write(tmp_path / "a")
    (tmp_path / ".export-x").mkdir()
    assert [run.path.name for run in load_runs(tmp_path)] == ["a", "b"]
