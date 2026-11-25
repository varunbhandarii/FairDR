"""The flexibility calibration command on small synthetic inputs."""

import argparse
import csv
import json
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import yaml

from fairdr.flexibility.trace import BATCH, SPOT, ClusterSeries
from scripts.calibrate_flexibility import (
    RAW,
    Scopes,
    anchor_starts,
    duration_factors,
    evaluate,
    helios_ceiling,
)

HOURS = 48


def series() -> ClusterSeries:
    it = np.vstack([np.full(HOURS, 100.0), np.full(HOURS, 300.0)])
    spot = np.vstack([np.full(HOURS, 10.0), np.full(HOURS, 30.0)])
    batch = np.vstack([np.full(HOURS, 45.0), np.linspace(0.0, 240.0, HOURS)])
    valid = np.ones(HOURS, dtype=bool)
    return ClusterSeries(it, it * 0.5, {SPOT: spot, BATCH: batch}, valid)


def test_evaluate_reports_fleet_clusters_and_pooled_groups() -> None:
    scopes = Scopes((0, 1), {"clusters": (0, 1), "heavy": (1,)})
    out = evaluate({"utilization": series()}, scopes, (1, 4))
    key = ("relief_share", "utilization", SPOT, "fleet", "all", 4, 0.95)
    assert out[key] == pytest.approx(0.1)
    assert out[("relief_mw", "utilization", SPOT, "cluster:1", "all", 1, 0.5)] == pytest.approx(
        30e-6
    )
    assert out[("depth", "utilization", SPOT, "pooled:clusters", "all", 1, 0.5)] == pytest.approx(
        0.1
    )
    assert ("relief_mw", "utilization", SPOT, "pooled:clusters", "all", 1, 0.5) not in out
    # Cluster 0 always reaches 40 percent with batch work; cluster 1 only in its second day,
    # so the pooled share of afternoon starts lies between.
    exceed = out[("exceed", "utilization", BATCH, "pooled:clusters", "start_14_16", 1, 40.0)]
    assert 0.5 < exceed < 1.0
    assert out[("mean_it_mw", "utilization", BATCH, "fleet", "all", 0, 0.0)] == pytest.approx(
        400e-6
    )


def test_evaluate_reports_the_window_mean_reference_beside_the_start() -> None:
    constant = evaluate({"ratio": series()}, Scopes((0, 1), {"clusters": (0, 1)}), (4,))
    for scope in ("fleet", "cluster:0", "pooled:clusters"):
        for level in (0.5, 0.95):
            head = ("ratio", SPOT, scope, "all", 4, level)
            assert constant[("depth_mean", *head)] == pytest.approx(constant[("depth", *head)])
        for percent in (5.0, 40.0):
            head = ("ratio", BATCH, scope, "start_14_16", 4, percent)
            assert constant[("exceed_mean", *head)] == constant[("exceed", *head)]
    growing = np.linspace(100.0, 147.0, HOURS)[None, :]
    rising = ClusterSeries(
        growing,
        growing * 0.5,
        {SPOT: np.full((1, HOURS), 20.0), BATCH: np.full((1, HOURS), 30.0)},
        np.ones(HOURS, dtype=bool),
    )
    out = evaluate({"ratio": rising}, Scopes((0,), {"clusters": (0,)}), (4,))
    # Load grows 1 W an hour: the start cap must absorb 3 W of growth, the mean cap only 1.5 W.
    start = out[("depth", "ratio", SPOT, "cluster:0", "all", 4, 0.5)]
    mean = out[("depth_mean", "ratio", SPOT, "cluster:0", "all", 4, 0.5)]
    assert mean > start
    assert out[("depth_mean", "ratio", SPOT, "fleet", "all", 4, 0.5)] == pytest.approx(mean)


def test_evaluate_with_a_bootstrap_index_uses_only_resampled_starts() -> None:
    scopes = Scopes((0,), {"clusters": (0,)})
    index = np.arange(HOURS, dtype=np.intp)[::-1].copy()
    plain = evaluate({"ratio": series()}, scopes, (2,))
    resampled = evaluate({"ratio": series()}, scopes, (2,), index)
    assert plain.keys() == resampled.keys()
    for key, value in plain.items():
        assert resampled[key] == pytest.approx(value, nan_ok=True)


def test_duration_factors_divide_by_the_one_hour_value() -> None:
    keys = [
        ("depth", "ratio", SPOT, "fleet", "all", 1, 0.95),
        ("depth", "ratio", SPOT, "fleet", "all", 4, 0.95),
        ("exceed", "ratio", SPOT, "fleet", "all", 4, 25.0),
    ]
    base = np.array([0.2, 0.15, 0.5])
    draws = np.array([[0.2, 0.1, 0.5], [0.1, 0.1, 0.5]])
    (row,) = duration_factors(keys, base, draws)
    assert row["hours"] == 4 and row["factor"] == pytest.approx(0.75)
    assert row["p05"] == pytest.approx(0.525) and row["p95"] == pytest.approx(0.975)


def test_anchor_starts_are_the_largest_calendar_at_three_in_the_afternoon() -> None:
    starts = anchor_starts(date(2020, 9, 1))
    assert len(starts) == 10
    assert starts[0] == (date(2020, 9, 8), 7 * 24 + 15)
    assert starts[-1] == (date(2020, 9, 21), 20 * 24 + 15)


def test_helios_ceiling_on_a_constant_cluster(tmp_path: Path) -> None:
    folder = tmp_path / "helios" / "data" / "Venus"
    folder.mkdir(parents=True)
    with (folder / "cluster_log.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["job_id", "vc", "gpu_num", "start_time", "end_time"])
        writer.writerow([1, "vcvGl", 8, "2020-08-01 00:00:00", "2020-10-01 00:00:00"])
    scenario = tmp_path / "scenario.yaml"
    scenario.write_text(
        yaml.safe_dump(
            {
                "topology": {
                    "gpus_per_node": 8,
                    "tenants": [{"tenant": "vcvGl", "quota_gpus": 16, "node_ids": [0, 1]}],
                },
                "power": {"gpu_tdp_w": 300, "bare_idle_w": 30, "host_w": 560},
            }
        ),
        encoding="utf-8",
    )
    result = helios_ceiling(tmp_path / "helios", scenario, 2, 0, (1, 4))
    assert result["jobs"] == 1 and result["gpus"] == 16
    expected = 1 - (2 * 560 + 16 * 30) / (2 * 560 + 16 * 30 + 8 * 210)
    depths = [r for r in result["statistics"] if r["quantity"] in ("depth", "depth_mean")]
    assert len(depths) == 2 * 2 * 2 * 4
    assert all(r["central"] == pytest.approx(expected) for r in depths)
    assert all(row["depth_4h"] == pytest.approx(expected) for row in result["anchor_days"])
    assert result["median_cohort_persistence"]["4"]["all"] == pytest.approx(1.0)
    json.dumps(result)


def test_load_tables_round_trip(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    from scripts.calibrate_flexibility import load_tables

    pod = {
        "day": [0, 0],
        "hour": [1, 2],
        "cluster_id": ["b", "a"],
        "gpu_spec_public": ["H20", "XPU-A"],
        "job_type_public": ["training", "online_inference"],
        "priority_class": ["LP", "HP"],
        "state_public": ["Unknown", "Standby"],
        "gpu_hours": [2.0, 1.0],
        "gpu_hours_null_util": [0.0, 0.0],
        "S0": [1.0, 0.0],
        "S25": [0.5, 0.0],
        "S50": [0.0, 0.0],
        "S75": [0.0, 0.0],
        "cpu_used_cores": [3.0, 0.0],
    }
    server = {
        "day": [0],
        "hour": [1],
        "cluster_id": ["c"],
        "gpu_spec_public": ["H20"],
        "gpu_count": [8],
        "cpu_capacity_cores": [96],
    }
    parquet.write_table(pyarrow.table(pod), tmp_path / "pod_hourly_agg.parquet")
    parquet.write_table(pyarrow.table(server), tmp_path / "server_hourly_agg.parquet")
    pod_table, server_table = load_tables(tmp_path)
    assert pod_table.clusters == ("a", "b", "c")
    assert pod_table.specs == ("H20", "XPU-A")
    assert pod_table.cluster.tolist() == [1, 0]
    assert pod_table.job_type.tolist() == [0, 1]
    assert pod_table.priority.tolist() == [1, 0]
    assert pod_table.standby.tolist() == [False, True]
    assert pod_table.hour.tolist() == [1, 2]
    assert server_table.cluster.tolist() == [2]


@pytest.mark.data
def test_published_figures_are_reproduced(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    if not (RAW / "pod_hourly_agg.parquet").exists():
        pytest.skip("Run scripts/fetch_flexibility.py first")
    from scripts.calibrate_flexibility import run

    args = argparse.Namespace(
        raw=RAW,
        helios=RAW.parents[1] / "raw" / "helios",
        scenario=Path("configs/scenarios/venus_full_all15.yaml"),
        out=tmp_path,
        replicates=0,
        seed=0,
        major_gpus=1000.0,
        training_share=0.2,
    )
    run(args, log=lambda _: None)
    validation = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    assert validation["max_abs_relative_difference_k"] < 1e-9
    assert validation["max_abs_relative_difference_caps"] < 1e-9
    assert validation["hourly_facility"]["max_abs_difference_mw"] < 1e-9
