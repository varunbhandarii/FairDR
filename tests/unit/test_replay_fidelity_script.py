"""The replay-fidelity script reads its window start from the slice it compares."""

import csv
import importlib.util
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "replay_fidelity.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("replay_fidelity", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _inputs(tmp_path: Path, first_start_ms: int, second_submit: str) -> tuple[Path, Path, Path]:
    """A full-window slice: jobs submitted 1 September 00:00:10 and 2 September 00:00:00."""
    slice_path = tmp_path / "slice.csv"
    _write(
        slice_path,
        ["job_id", "tenant", "user", "submit_ms", "service_ms", "gpus", "recorded_nodes"]
        + ["carry_over", "state"],
        [
            [5, "A", "u", 0, 1_000, 1, 1, "true", "COMPLETED"],
            [7, "A", "u", 10_000, 5_000, 1, 1, "false", "COMPLETED"],
            [8, "B", "v", 86_400_000, 5_000, 1, 1, "false", "COMPLETED"],
        ],
    )
    log = tmp_path / "cluster_log.csv"
    _write(
        log,
        ["job_id", "submit_time", "start_time"],
        [
            [5, "2020-08-31 23:00:00", "2020-08-31 23:00:00"],
            [7, "2020-09-01 00:00:10", "2020-09-01 00:00:40"],
            [8, second_submit, "2020-09-02 00:00:00"],
        ],
    )
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(log, "data/Venus/cluster_log.csv")
    run = tmp_path / "run"
    run.mkdir()
    _write(
        run / "observations.csv",
        ["job_id", "first_start_ms"],
        [[5, 0], [7, first_start_ms], [8, 86_400_000]],
    )
    return slice_path, archive, run


def test_exact_starts_are_measured_from_the_slices_own_window_start(tmp_path: Path) -> None:
    script = _script()
    # Job 7 starts in the replay exactly when it started on 1 September: 40 s after midnight.
    unstarted, rows = script.compare(*_inputs(tmp_path, 40_000, "2020-09-02 00:00:00"))
    assert unstarted == 0
    assert rows == {"A": [(30.0, 30.0, True)], "B": [(0.0, 0.0, True)]}
    (tmp_path / "late").mkdir()
    _, late = script.compare(*_inputs(tmp_path / "late", 41_000, "2020-09-02 00:00:00"))
    assert late["A"] == [(30.0, 31.0, False)]


def test_new_jobs_must_agree_on_one_window_start(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="window start"):
        _script().compare(*_inputs(tmp_path, 40_000, "2020-09-02 00:00:01"))
