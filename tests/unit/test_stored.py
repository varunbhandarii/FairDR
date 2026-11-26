import json
from pathlib import Path

import pytest

from fairdr.metrics.stored import (
    AttributionSettings,
    RunManifest,
    load_manifest,
    load_observations,
    load_run,
    load_runs,
)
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


ATTRIBUTIONS = (
    "event_id,job_id,tenant,window_end_ms,attributed_ms,direct_ms,indirect_ms,residual_ms\n"
    "1,3,B,7260000,3780000,3600000,180000,60000\n"
)
PLACEBOS = (
    "event_id,tenant,branch,held_job_id,statistic_gpu_ms,hold_offset_ms\n1,B,0,3,8000,300000\n"
)
WINDOWS = (
    "event_id,cut_ms,window_end_ms,clipped,after_window_gpu_ms,counterfactual_digest,"
    "eligible_pairs,placebo_digests\n"
    f'1,2400000,7260000,true,120000,{"ab" * 32},"{{""B"":19}}","[""{"cd" * 32}""]"\n'
)


def _with_attribution(folder: Path, **overrides: str) -> Path:
    files = {
        "attributions.csv": ATTRIBUTIONS,
        "placebos.csv": PLACEBOS,
        "windows.csv": WINDOWS,
    }
    files.update(overrides)
    _write(folder, **files)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["attribution"] = {"status": "provided", "window_ms": 43_200_000, "placebo_k": 19}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return folder


def test_attribution_exports_read_back(tmp_path: Path) -> None:
    run = load_run(_with_attribution(tmp_path / "run"))
    assert run.attribution is not None
    assert (run.attribution.window_ms, run.attribution.placebo_k) == (43_200_000, 19)
    (window,) = run.attribution.windows
    assert (window.window.event_id, window.window.end_ms, window.window.clipped) == (
        1,
        7_260_000,
        True,
    )
    assert (window.after_window_gpu_ms, window.eligible_pairs) == (120_000, (("B", 19),))
    assert window.placebo_digests == ("cd" * 32,)
    (row,) = run.attribution.attributions
    assert (row.attributed_ms, row.direct_ms, row.indirect_ms, row.residual_ms) == (
        3_780_000,
        3_600_000,
        180_000,
        60_000,
    )
    (placebo,) = run.attribution.placebos
    assert (placebo.statistic_gpu_ms, placebo.hold_offset_ms) == (8_000, 300_000)
    assert load_run(_write(tmp_path / "plain")).attribution is None


@pytest.mark.parametrize(
    ("name", "text", "message"),
    [
        ("windows.csv", WINDOWS.replace(",true,", ",yes,"), "true or false"),
        ("windows.csv", WINDOWS.replace("ab" * 32, "ab"), "Invalid digest"),
        ("windows.csv", WINDOWS.replace('""B"":19', '""B"":-1'), "eligible pairs"),
        ("attributions.csv", ATTRIBUTIONS.replace(",60000\n", ",\n"), "attributions.csv:2"),
        ("placebos.csv", PLACEBOS.replace("hold_offset_ms", "offset"), "unexpected columns"),
    ],
)
def test_malformed_attribution_exports_raise(
    tmp_path: Path, name: str, text: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_run(_with_attribution(tmp_path / "run", **{name: text}))


def test_a_manifest_and_observations_read_alone_match_the_loaded_run(tmp_path: Path) -> None:
    for folder in (_write(tmp_path / "plain"), _with_attribution(tmp_path / "attributed")):
        run = load_run(folder)
        assert load_manifest(folder) == RunManifest.of(run)
        assert load_observations(folder) == run.observations
    attributed = load_manifest(tmp_path / "attributed")
    assert attributed.attribution == AttributionSettings(43_200_000, 19)
    assert (attributed.root_seed, attributed.policy) == (run.root_seed, run.policy)
    # The manifest alone is read without the files it lists.
    (tmp_path / "attributed" / "placebos.csv").unlink()
    assert load_manifest(tmp_path / "attributed") == attributed


def test_attribution_files_must_exist_when_the_manifest_says_so(tmp_path: Path) -> None:
    folder = _with_attribution(tmp_path / "run")
    (folder / "placebos.csv").unlink()
    with pytest.raises(FileNotFoundError):
        load_run(folder)


SHAKEN_WINDOWS = (
    "event_id,cut_ms,window_end_ms,clipped,after_window_gpu_ms,counterfactual_digest,"
    "eligible_pairs,placebo_digests,shaken_pairs,shake_digests\n"
    f'1,2400000,7260000,true,120000,{"ab" * 32},"{{""B"":19}}","[""{"cd" * 32}""]",'
    f'"{{""B"":13}}","[[""{"ef" * 32}"",""{"01" * 32}""]]"\n'
)
SHAKES = (
    "event_id,tenant,branch,held_job_id,hold_start_ms,indirect_gpu_ms\n1,B,0,3,6900000,1440000\n"
)


def test_shaken_pair_exports_read_back(tmp_path: Path) -> None:
    folder = _with_attribution(tmp_path / "run", **{"windows.csv": SHAKEN_WINDOWS})
    (folder / "shakes.csv").write_text(SHAKES, encoding="utf-8", newline="")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    manifest["attribution"]["shake_k"] = 19
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run = load_run(folder)
    assert run.attribution is not None and run.attribution.shake_k == 19
    (window,) = run.attribution.windows
    assert window.shaken_pairs == (("B", 13),)
    assert window.shake_digests == (("ef" * 32, "01" * 32),)
    (shake,) = run.attribution.shakes
    assert (shake.held_job_id, shake.hold_start_ms, shake.indirect_gpu_ms) == (
        3,
        6_900_000,
        1_440_000,
    )
    # An export from before shaken pairs has neither the file nor the columns.
    older = load_run(_with_attribution(tmp_path / "older"))
    assert older.attribution is not None
    assert (older.attribution.shake_k, older.attribution.shakes) == (0, ())
