"""Synthetic slice tests; no downloaded trace required."""

import csv
import hashlib
from pathlib import Path

import pytest

from fairdr.workload.helios import materialize_slice


def test_materializer_carry_order_and_hash(tmp_path: Path) -> None:
    venus = tmp_path / "raw" / "data" / "Venus"
    venus.mkdir(parents=True)
    rows = [
        (
            "20",
            "A",
            "u",
            "2020-09-20 20:00:00",
            "2020-09-20 21:00:00",
            "2020-09-22 00:00:00",
            "97200",
            "0",
            "8",
            "1",
            "COMPLETED",
        ),
        (
            "10",
            "A",
            "u",
            "2020-09-20 23:00:00",
            "2020-09-21 01:00:00",
            "2020-09-22 01:00:00",
            "86400",
            "0",
            "2",
            "1",
            "COMPLETED",
        ),
        (
            "30",
            "A",
            "u",
            "2020-09-21 00:00:01",
            "2020-09-21 00:00:02",
            "2020-09-21 00:00:03",
            "1",
            "1",
            "1",
            "1",
            "COMPLETED",
        ),
        (
            "40",
            "vcEhP",
            "u",
            "2020-09-21 00:00:02",
            "2020-09-21 00:00:03",
            "2020-09-21 00:00:04",
            "1",
            "1",
            "1",
            "1",
            "COMPLETED",
        ),
    ]
    with (venus / "cluster_log.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            (
                "job_id",
                "vc",
                "user",
                "submit_time",
                "start_time",
                "end_time",
                "duration",
                "queue",
                "gpu_num",
                "node_num",
                "state",
            )
        )
        w.writerows(rows)
    out = tmp_path / "slice.csv"
    metadata = materialize_slice(tmp_path / "raw", "2020-09-21", "2020-09-23", out, tenants=("A",))
    with out.open(newline="") as f:
        records = list(csv.DictReader(f))
    service = {r["job_id"]: int(r["service_ms"]) for r in records}
    # Job 20 was running at the window start with 24 h left of its 27 h; job 10 was queued.
    assert service["20"] == 86_400_000
    assert service["10"] == 86_400_000
    assert [(r["job_id"], r["submit_ms"]) for r in records] == [
        ("20", "0"),
        ("10", "1"),
        ("30", "1000"),
    ]
    assert metadata["counts"] == {"new": 1, "running_carry": 1, "queued_carry": 1}
    assert metadata["inputs_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert b"\r\n" not in out.read_bytes()
    assert (
        materialize_slice(tmp_path / "raw", "2020-09-21", "2020-09-23", out, tenants=("A",))
        == metadata
    )


def test_invalid_tenant_selection(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exactly one"):
        materialize_slice(tmp_path, "2020-09-21", "2020-09-23", tmp_path / "out.csv")
