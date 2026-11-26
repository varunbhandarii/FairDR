"""Scenario configurations come from the quota table, numbered per scenario, by script only."""

import csv
import hashlib
import json
from pathlib import Path

import pytest

from fairdr.config import load_config
from fairdr.experiments import single
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import JobHistory, history_path, read_history, write_history
from scripts.generate_scenarios import generate, render

COLUMNS = [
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
# Byte order puts upper case first: vcB < vcC < vcD < vcE < vca < vcb.
QUOTAS = {"vca": 2, "vcB": 1, "vcC": 3, "vcb": 1, "vcD": 2, "vcE": 1}
SAMPLE_TENANTS = ("vcB", "vcC", "vcD", "vca", "vcb")
COMMITTED = Path(__file__).resolve().parents[2] / "configs/scenarios"
FULL_WINDOW = ("venus_full_all15", "venus_full_top5", "venus_full_no_cancelled")
# Full-window job IDs run 1 to 12, two per tenant in QUOTAS order (COMPLETED, then CANCELLED).
# vcE's CANCELLED job ends last overall, vcE's COMPLETED job last among kept jobs, and vca's
# CANCELLED job last among the sample's five tenants.
FULL_ENDS = {12: "2020-10-05 06:00:00", 11: "2020-10-03 00:00:00", 2: "2020-10-01 12:00:00"}


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def write_slice(path: Path, rows: list[list[object]], start: str, end: str) -> None:
    write_csv(path, COLUMNS, rows)
    sidecar = {"window_start": f"{start} 00:00:00", "window_end": f"{end} 00:00:00"}
    path.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")


def repository(root: Path) -> Path:
    write_csv(
        root / "data/interim/quota.csv",
        ["tenant", "quota_gpus", "quota_nodes"],
        [[tenant, 8 * nodes, nodes] for tenant, nodes in QUOTAS.items()],
    )
    full = [
        [index + 1, tenant, "u", 1000 * (index + 1), 60_000, 1, 1, "false", state]
        for index, (tenant, state) in enumerate(
            (tenant, state) for tenant in QUOTAS for state in ("COMPLETED", "CANCELLED")
        )
    ]
    write_slice(root / "data/interim/full.csv", full, "2020-09-01", "2020-09-27")
    # Odd job IDs have a user history of that many minutes; even ones have none.
    write_history(
        history_path(root / "data/interim/full.csv"),
        {row[0]: JobHistory(0, row[0] * 60_000 if row[0] % 2 else None) for row in full},
    )
    sample = [
        [100 + index, tenant, "u", 1000, 60_000, 1, 1, "false", "FAILED"]
        for index, tenant in enumerate(SAMPLE_TENANTS)
    ]
    write_slice(root / "data/interim/sample.csv", sample, "2020-09-21", "2020-09-23")
    write_csv(
        root / "raw/data/Venus/cluster_log.csv",
        ["job_id", "end_time"],
        [[100 + index, f"2020-09-2{2 + index % 2} 0{index}:00:00"] for index in range(5)]
        + [[job_id, FULL_ENDS.get(job_id, "2020-09-10 00:00:00")] for job_id in range(1, 13)]
        + [[999, "2020-10-30 00:00:00"]],
    )
    return root


def run(root: Path) -> dict[str, Path]:
    return generate(
        root,
        full=Path("data/interim/full.csv"),
        sample=Path("data/interim/sample.csv"),
        quotas=Path("data/interim/quota.csv"),
        raw_dir=Path("raw"),
        output=Path("configs/scenarios"),
    )


def test_every_scenario_is_numbered_from_the_quota_table_in_byte_order(tmp_path: Path) -> None:
    written = run(repository(tmp_path))
    assert set(written) == {
        "venus_full_all15",
        "venus_full_top5",
        "venus_full_no_cancelled",
        "venus_top5_2day",
    }
    configs = {name: load_config(path) for name, path in written.items()}
    full = configs["venus_full_all15"].topology.tenants
    assert [(t.tenant, t.quota_gpus, t.node_ids) for t in full] == [
        ("vcB", 8, (0,)),
        ("vcC", 24, (1, 2, 3)),
        ("vcD", 16, (4, 5)),
        ("vcE", 8, (6,)),
        ("vca", 16, (7, 8)),
        ("vcb", 8, (9,)),
    ]
    assert configs["venus_full_no_cancelled"].topology == configs["venus_full_all15"].topology


def test_both_five_tenant_scenarios_renumber_from_zero(tmp_path: Path) -> None:
    configs = {name: load_config(path) for name, path in run(repository(tmp_path)).items()}
    top = configs["venus_full_top5"].topology
    assert top == configs["venus_top5_2day"].topology
    assert [(t.tenant, t.node_ids) for t in top.tenants] == [
        ("vcB", (0,)),
        ("vcC", (1, 2, 3)),
        ("vcD", (4, 5)),
        ("vca", (6, 7)),
        ("vcb", (8,)),
    ]


def test_workloads_horizons_and_derived_slices(tmp_path: Path) -> None:
    root = repository(tmp_path)
    configs = {name: load_config(path) for name, path in run(root).items()}
    assert {name: config.workload_path for name, config in configs.items()} == {
        "venus_full_all15": "data/interim/full.csv",
        "venus_full_top5": "data/interim/full_top5.csv",
        "venus_full_no_cancelled": "data/interim/full_no_cancelled.csv",
        "venus_top5_2day": "data/interim/sample.csv",
    }
    # Each horizon is one day past the latest recorded end of that scenario's own jobs,
    # from its window start: 2020-09-01 for the full window, 2020-09-21 for the sample.
    hours = {name: config.horizon_ms // 3_600_000 for name, config in configs.items()}
    assert hours == {
        "venus_full_all15": 35 * 24 + 6,
        "venus_full_no_cancelled": 33 * 24,
        "venus_full_top5": 31 * 24 + 12,
        "venus_top5_2day": 3 * 24 + 3,
    }
    assert all(config.horizon_ms % 3_600_000 == 0 for config in configs.values())
    with (root / "data/interim/full_top5.csv").open(encoding="utf-8") as stream:
        top_rows = list(csv.DictReader(stream))
    assert {row["tenant"] for row in top_rows} == set(SAMPLE_TENANTS)
    with (root / "data/interim/full_no_cancelled.csv").open(encoding="utf-8") as stream:
        kept = list(csv.DictReader(stream))
    assert len(kept) == len(QUOTAS) and {row["state"] for row in kept} == {"COMPLETED"}
    sidecar = json.loads((root / "data/interim/full_no_cancelled.json").read_text("utf-8"))
    assert sidecar["row_count"] == len(QUOTAS) and sidecar["source"] == "full.csv"
    assert all(b"\r\n" not in path.read_bytes() for path in (root / "configs/scenarios").iterdir())


def test_full_window_scenarios_carry_the_main_model_and_the_sample_its_registered_one(
    tmp_path: Path,
) -> None:
    configs = {name: load_config(path) for name, path in run(repository(tmp_path)).items()}
    model = {
        name: (
            config.power.drain_empty_nodes,
            config.checkpoint.interval_ms,
            config.engine.dispatch,
        )
        for name, config in configs.items()
    }
    assert model == {
        "venus_full_all15": (True, 1_800_000, "easy"),
        "venus_full_top5": (True, 1_800_000, "easy"),
        "venus_full_no_cancelled": (True, 1_800_000, "easy"),
        "venus_top5_2day": (False, None, "fifo"),
    }


def test_derived_slices_carry_the_full_window_history_of_their_jobs(tmp_path: Path) -> None:
    root = repository(tmp_path)
    run(root)
    full = read_history(history_path(root / "data/interim/full.csv"))
    for name in ("full_top5", "full_no_cancelled"):
        target = root / f"data/interim/{name}.csv"
        with target.open(encoding="utf-8") as stream:
            jobs = {int(row["job_id"]) for row in csv.DictReader(stream)}
        history = read_history(history_path(target))
        assert history == {job_id: full[job_id] for job_id in jobs}
        sidecar = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
        digest = hashlib.sha256(history_path(target).read_bytes()).hexdigest()
        assert sidecar["history_sha256"] == digest


def test_the_full_window_history_is_required_and_must_match_the_slice(tmp_path: Path) -> None:
    root = repository(tmp_path)
    histories = history_path(root / "data/interim/full.csv")
    text = histories.read_text(encoding="utf-8")
    histories.write_text(text + "99,0,\n", encoding="utf-8", newline="")
    with pytest.raises(ValueError, match="exactly the full window's jobs"):
        run(root)
    histories.unlink()
    with pytest.raises(ValueError, match="scheduler history file full.scheduler.csv"):
        run(root)


@pytest.mark.parametrize("name", FULL_WINDOW)
def test_a_generated_full_window_scenario_runs_with_its_history_and_fails_without(
    tmp_path: Path, name: str
) -> None:
    root = repository(tmp_path)
    config = load_config(run(root)[name])
    assert config.engine.dispatch == "easy" and config.reads_scheduler_history
    workload = root / config.workload_path
    jobs = HeliosSliceAdapter.for_config(config).load(workload, root_seed=0)
    build_engine_inputs(config, jobs, ())
    history = single.history_bytes(root, config)
    assert history is not None and history == history_path(workload).read_bytes()
    provenance = single.Provenance("a" * 40, b"lock", workload.read_bytes(), history)
    prepared = single.prepare(config, jobs, (), provenance=provenance)
    assert prepared.identity.history_sha256 == hashlib.sha256(history).hexdigest()
    history_path(workload).unlink()
    with pytest.raises(ValueError, match="scheduler history file"):
        HeliosSliceAdapter.for_config(config).load(workload, root_seed=0)
    with pytest.raises(ValueError, match="scheduler history file"):
        single.history_bytes(root, config)


def test_inputs_outside_the_repository_and_fractional_quotas_are_rejected(
    tmp_path: Path,
) -> None:
    root = repository(tmp_path / "repo")
    with pytest.raises(ValueError, match="inside the repository"):
        generate(root, full=tmp_path / "elsewhere.csv")
    write_csv(
        root / "data/interim/quota.csv", ["tenant", "quota_gpus", "quota_nodes"], [["vca", 12, 1]]
    )
    with pytest.raises(ValueError, match="whole nodes"):
        run(root)


@pytest.mark.parametrize("name", (*FULL_WINDOW, "venus_top5_2day"))
def test_the_committed_scenarios_are_in_generator_format(name: str) -> None:
    path = COMMITTED / f"{name}.yaml"
    config = load_config(path)
    assert render(config) == path.read_text(encoding="utf-8")
    assert config.engine.dispatch == ("fifo" if name == "venus_top5_2day" else "easy")
