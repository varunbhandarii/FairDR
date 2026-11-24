"""The accuracy report covers every prediction scenario with exact within-100% shares."""

import csv
from pathlib import Path

from scripts.report_prediction_accuracy import report


def test_report_covers_levels_early_termination_and_the_heavy_tail(tmp_path: Path) -> None:
    path = tmp_path / "jobs.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["job_id", "service_ms", "state"])
        writer.writerow([1, 3_600_000, "COMPLETED"])
        writer.writerow([2, 900_000, "CANCELLED"])
        writer.writerow([61, 3_600_000, "COMPLETED"])
    rows = report(path, seed=0)
    keys = [(r["prediction_error"], r["heavy_tail"], r["early_termination"]) for r in rows]
    levels = ["0", "0.1", "0.25", "0.5", "1"]
    assert keys == [
        *((level, False, False) for level in levels),
        *((level, False, True) for level in levels),
        ("0", True, False),
        ("0", True, True),
    ]
    assert all(row["jobs"] == 3 for row in rows)
    assert rows[0]["relative_rmse"] == 0.0 and rows[0]["within_100_percent"] == "1/1"
    # Job 61 draws the 1.50 component of the mixture and lands far above its true service.
    assert rows[10]["within_100_percent"] == "2/3"
    assert rows[5]["relative_rmse"] != 0.0 and rows[5] != rows[0]
    assert report(path, seed=0) == rows
