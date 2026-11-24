"""Accuracy report covers all five configured prediction levels."""

import csv

from scripts.report_prediction_accuracy import report


def test_report_levels_and_oracle(tmp_path):
    path = tmp_path / "jobs.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["job_id", "service_ms", "state"])
        writer.writerow([1, 3600000, "COMPLETED"])
        writer.writerow([2, 900000, "CANCELLED"])
    rows = report(path, seed=7)
    assert [row["error_percent"] for row in rows] == [0, 10, 25, 50, 100]
    assert all(row["jobs"] == 2 for row in rows)
    assert rows[0]["within_100_percent_share"] == 1.0
    assert report(path, seed=7) == rows
