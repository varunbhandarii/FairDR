"""Recorded Venus occupancy, cohort persistence and the all-ON power ceiling."""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from fairdr.workload.venus_occupancy import (
    Intervals,
    NodePower,
    cluster_power,
    cohort_persistence,
    hourly_occupancy,
    read_intervals,
    running_at,
)


def intervals(*rows: tuple[float, float, float]) -> Intervals:
    starts, ends, gpus = (np.array(column, dtype=np.float64) for column in zip(*rows, strict=True))
    return Intervals(starts, ends, gpus)


def test_hourly_occupancy_integrates_each_hour_exactly() -> None:
    jobs = intervals((0.5, 2.25, 2.0), (-3.0, 1.0, 8.0), (2.5, 9.0, 4.0))
    np.testing.assert_allclose(hourly_occupancy(jobs, 3), [1.0 + 8.0, 2.0, 0.5 + 2.0])
    with pytest.raises(ValueError, match="positive"):
        hourly_occupancy(jobs, 0)


def test_running_at_counts_starts_but_not_ends() -> None:
    jobs = intervals((1.0, 2.0, 8.0), (1.5, 3.0, 4.0))
    np.testing.assert_allclose(
        running_at(jobs, np.array([0.5, 1.0, 1.5, 2.0, 3.0])), [0, 8, 12, 4, 0]
    )


def test_cohort_persistence_follows_the_jobs_running_at_the_start() -> None:
    jobs = intervals((0.0, 2.0, 8.0), (0.0, 5.0, 8.0), (1.0, 9.0, 16.0))
    persistence = cohort_persistence(jobs, np.array([0.0, 0.5, 6.0, 10.0]), 3.0)
    # At 0 and 0.5 only the job ending at 5 of the two running survives 3 hours; at 6 the long
    # job ends at 9, exactly 3 hours later, so it does not count; at 10 nothing runs.
    np.testing.assert_allclose(persistence[:3], [0.5, 0.5, 0.0])
    assert np.isnan(persistence[3])
    with pytest.raises(ValueError, match="nonnegative"):
        cohort_persistence(jobs, np.array([0.0]), -1.0)


def test_intervals_validate() -> None:
    with pytest.raises(ValueError, match="end after"):
        intervals((2.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="align"):
        Intervals(np.zeros(2), np.zeros(1), np.zeros(2))


def test_cluster_power_pauses_every_running_gpu_to_bare_idle() -> None:
    power = NodePower(nodes=2)
    assert power.gpus == 16 and power.floor_w == 2 * 560 + 16 * 30
    it, removable = cluster_power(np.array([0.0, 8.0, 20.0]), power)
    np.testing.assert_allclose(removable, [0.0, 8 * 210, 16 * 210])
    np.testing.assert_allclose(it, power.floor_w + removable)


def write_log(raw: Path, rows: list[dict[str, str]]) -> None:
    folder = raw / "data" / "Venus"
    folder.mkdir(parents=True)
    fields = ["job_id", "vc", "gpu_num", "start_time", "end_time"]
    with (folder / "cluster_log.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_read_intervals_applies_merges_drops_and_the_window(tmp_path: Path) -> None:
    def row(job: int, vc: str, gpus: str, start: str, end: str) -> dict[str, str]:
        return {"job_id": str(job), "vc": vc, "gpu_num": gpus, "start_time": start, "end_time": end}

    write_log(
        tmp_path,
        [
            row(1, "vcvGl", "8", "2020-09-01 01:00:00", "2020-09-01 03:30:00"),
            row(2, "vcbIW", "4", "2020-08-31 23:00:00", "2020-09-01 01:00:00"),  # merged
            row(3, "vcEhP", "4", "2020-09-01 01:00:00", "2020-09-01 02:00:00"),  # dropped
            row(4, "vcvGl", "0", "2020-09-01 01:00:00", "2020-09-01 02:00:00"),  # no GPUs
            row(5, "vcvGl", "2", "2020-09-02 01:00:00", "2020-09-02 02:00:00"),  # after window
            row(6, "vcKeu", "2", "2020-09-01 01:00:00", "2020-09-01 02:00:00"),  # other tenant
            row(7, "vcvGl", "2", "", "2020-09-01 02:00:00"),  # never started
        ],
    )
    found = read_intervals(
        tmp_path, frozenset({"vcvGl"}), datetime(2020, 9, 1), datetime(2020, 9, 2)
    )
    np.testing.assert_allclose(found.start_h, [1.0, -1.0])
    np.testing.assert_allclose(found.end_h, [3.5, 1.0])
    np.testing.assert_allclose(found.gpus, [8.0, 4.0])
    with pytest.raises(ValueError, match="Empty window"):
        read_intervals(tmp_path, frozenset(), datetime(2020, 9, 2), datetime(2020, 9, 1))
