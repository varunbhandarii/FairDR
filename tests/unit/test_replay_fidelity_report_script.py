"""The replay-fidelity report on a hand-checked two-tenant slice."""

import csv
import importlib.util
import json
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "replay_fidelity_report.py"
HOUR = 3_600_000
DAY = 86_400_000


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("replay_fidelity_report", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


# Job 1 runs at the 1 September window start; jobs 2 and 4 arrive on 1 and 2 September and
# job 3 on 11 September. Recorded: job 3 waits 60 s and runs 1 h; the others start at once.
# Simulated: job 3 starts at once and runs 1 h; job 4 waits 100 s.
SLICE = [
    [1, "A", "u", 0, HOUR, 4, 1, "true", "COMPLETED"],
    [2, "A", "u", 10_000, 2 * HOUR, 2, 1, "false", "COMPLETED"],
    [3, "A", "u", 10 * DAY, HOUR, 8, 1, "false", "COMPLETED"],
    [4, "B", "v", DAY, 1_000_000, 1, 1, "false", "COMPLETED"],
]
TRACE = [
    [1, "2020-08-31 22:00:00", "2020-08-31 23:00:00", "2020-09-01 01:00:00"],
    [2, "2020-09-01 00:00:10", "2020-09-01 00:00:10", "2020-09-01 02:00:10"],
    [3, "2020-09-11 00:00:00", "2020-09-11 00:01:00", "2020-09-11 01:01:00"],
    [4, "2020-09-02 00:00:00", "2020-09-02 00:00:00", "2020-09-02 00:16:40"],
]
RUN = [
    [1, 0, HOUR],
    [2, 10_000, 10_000 + 2 * HOUR],
    [3, 10 * DAY, 10 * DAY + HOUR],
    [4, DAY + 100_000, DAY + 1_100_000],
]


def _inputs(tmp_path: Path, trace=TRACE, run=RUN) -> tuple[Path, Path, Path]:
    slice_path = tmp_path / "slice.csv"
    _write(
        slice_path,
        ["job_id", "tenant", "user", "submit_ms", "service_ms", "gpus", "recorded_nodes"]
        + ["carry_over", "state"],
        SLICE,
    )
    log = tmp_path / "cluster_log.csv"
    _write(log, ["job_id", "submit_time", "start_time", "end_time"], trace)
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(log, "data/Venus/cluster_log.csv")
    folder = tmp_path / "run"
    folder.mkdir()
    _write(folder / "observations.csv", ["job_id", "first_start_ms", "finish_ms"], run)
    tenants = [{"tenant": name, "quota_gpus": 8, "node_ids": [i]} for i, name in enumerate("AB")]
    manifest = {"configuration": {"topology": {"tenants": tenants}}}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return slice_path, archive, folder


def _rows(tmp_path: Path, against: bool = False) -> dict[tuple[str, str], dict]:
    script = _script()
    slice_path, archive, run = _inputs(tmp_path)
    jobs = script.load_slice(slice_path)
    simulated, quotas = script.run_spans(run, jobs)
    reference = script.run_spans(run, jobs)[0] if against else script.recorded_spans(archive, jobs)
    rows = script.report(jobs, reference, simulated, quotas)
    return {(str(row["window"]), str(row["tenant"])): row for row in rows}


def test_queue_and_completion_metrics_follow_the_hand_derivation(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    a = rows[("full", "A")]
    # Recorded waits [0, 60] s, simulated [0, 0]: CDFs at 0 are 1/2 and 1.
    assert a["jobs"] == 2 and a["ks"] == 0.5 and a["wasserstein_s"] == 30
    assert a["p50_error_s"] == -30 and a["p90_error_s"] == pytest.approx(-54)
    assert (a["zero_wait_reference"], a["zero_wait_simulated"]) == (0.5, 1.0)
    # Recorded JCTs 7,200 s and 3,660 s, simulated 7,200 s and 3,600 s.
    assert a["mean_jct_error"] == pytest.approx(5_400 / 5_430 - 1)
    pooled = rows[("full", "all")]
    assert pooled["jobs"] == 3 and pooled["mean_queue_simulated_s"] == pytest.approx(100 / 3)


def test_the_september_window_keeps_only_submissions_from_day_10_to_22(tmp_path: Path) -> None:
    rows = _rows(tmp_path)
    assert {key for key in rows if key[0] == "11-22"} == {("11-22", "A"), ("11-22", "all")}
    assert rows[("11-22", "all")]["jobs"] == 1
    assert rows[("11-22", "all")]["mean_queue_reference_s"] == 60


def test_utilization_compares_hourly_busy_gpus_of_the_same_jobs(tmp_path: Path) -> None:
    a = _rows(tmp_path)[("full", "A")]
    # 16 GPU-hours in both over 624 hours of an 8-GPU quota.
    assert a["utilization_reference"] == pytest.approx(16 / 624 / 8)
    assert a["utilization_simulated"] == pytest.approx(16 / 624 / 8)
    # Job 3's recorded hour starts 60 s late: 8 GPUs x 1/60 h moves into the next hour.
    assert a["utilization_hourly_mae"] == pytest.approx(2 * 8 / 60 / 624 / 8)
    (tmp_path / "w").mkdir()
    window = _rows(tmp_path / "w")[("11-22", "A")]
    assert window["utilization_simulated"] == pytest.approx(8 / 288 / 8)


def test_a_run_against_itself_has_no_distance(tmp_path: Path) -> None:
    for row in _rows(tmp_path, against=True).values():
        assert row["ks"] == 0 and row["wasserstein_s"] == 0 and row["mean_jct_error"] == 0
        assert row["utilization_hourly_mae"] == 0


def test_inconsistent_window_starts_and_unfinished_jobs_are_rejected(tmp_path: Path) -> None:
    script = _script()
    shifted = [*TRACE[:3], [4, "2020-09-02 00:00:01", "2020-09-02 00:00:01", "2020-09-02 00:16:41"]]
    slice_path, archive, _ = _inputs(tmp_path, trace=shifted)
    with pytest.raises(ValueError, match="window start"):
        script.recorded_spans(archive, script.load_slice(slice_path))
    unfinished = [*RUN[:3], [4, "", ""]]
    (tmp_path / "u").mkdir()
    slice_path, _, run = _inputs(tmp_path / "u", run=unfinished)
    with pytest.raises(ValueError, match="horizon"):
        script.run_spans(run, script.load_slice(slice_path))
