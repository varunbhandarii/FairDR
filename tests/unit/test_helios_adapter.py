"""Unit tests for deterministic Helios workload adaptation."""

import csv
from dataclasses import asdict

import pytest

from fairdr.workload.adapter import HeliosSliceAdapter

FIELDS = [
    "job_id",
    "tenant",
    "user",
    "submit_ms",
    "service_ms",
    "gpus",
    "recorded_nodes",
    "carry_over",
    "state",
]


def make_csv(tmp_path, rows):
    path = tmp_path / "slice.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def sample(job_id=1, tenant="A", gpus=2):
    return dict(
        job_id=job_id,
        tenant=tenant,
        user="u",
        submit_ms=0,
        service_ms=10000,
        gpus=gpus,
        recorded_nodes=1,
        carry_over="true",
        state="RUNNING",
    )


def test_deterministic_order_independent(tmp_path):
    adapter = HeliosSliceAdapter({"A": 8, "B": 16})
    rows = [sample(1), sample(2, "B", 10)]
    a = adapter.load(make_csv(tmp_path, rows), root_seed=7)
    b = adapter.load(make_csv(tmp_path, list(reversed(rows))), root_seed=7)
    assert {j.job_id: asdict(j) for j in a} == {j.job_id: asdict(j) for j in b}
    assert a[0].predicted_service_ms == a[0].service_ms
    assert a[0].ckpt_interval_ms is None
    assert a[0].restore_ms == 40000
    assert a[1].restore_ms == 60000
    assert all(700 <= j.active_power_frac_permille <= 870 for j in a)
    assert all(0 <= j.priority_tier <= 2 for j in a)


@pytest.mark.parametrize(
    "rows,quotas",
    [
        ([sample(1), sample(1)], {"A": 8}),
        ([sample(1, "B")], {"A": 8}),
        ([sample(1, "A", 9)], {"A": 8}),
        ([sample(-1)], {"A": 8}),
    ],
)
def test_rejects_invalid_jobs(tmp_path, rows, quotas):
    with pytest.raises(ValueError):
        HeliosSliceAdapter(quotas).load(make_csv(tmp_path, rows), root_seed=0)


def test_invalid_seed(tmp_path):
    with pytest.raises(ValueError):
        HeliosSliceAdapter().load(make_csv(tmp_path, [sample()]), root_seed=-1)
