"""The parallel sweep runner: identical results in any process layout, resumable, indexed."""

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from fairdr.config import RunConfig, SweepConfig
from fairdr.experiments import single, sweep
from fairdr.experiments.identity import canonical_config
from fairdr.experiments.sweep import (
    Attribution,
    SweepFailedError,
    load_calendar,
    load_reference_draws,
    plan,
    run_sweep,
    with_window,
)
from fairdr.metrics.stored import load_run
from fairdr.model.inputs import CurtailmentEvent

COMMIT = "a" * 40
LOCK = b"lock"
SLICE = (
    "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
    "1,A,u,0,4000000,4,1,true,COMPLETED\n"
    "2,A,u,0,2000000,4,1,true,COMPLETED\n"
    "3,B,u,0,6000000,8,1,true,COMPLETED\n"
    "4,B,u,1,1000000,8,1,true,COMPLETED\n"
    "5,A,u,5000,3000000,8,1,false,COMPLETED\n"
    "6,B,u,700000,500000,2,1,false,FAILED\n"
)
EVENT = {"event_id": 1, "notice_ms": 600_000, "start_ms": 1_200_000, "end_ms": 2_400_000}


def _sweep(**grid: list[Any]) -> SweepConfig:
    base = RunConfig.model_validate(
        {
            "workload_path": "slice.csv",
            "topology": {
                "tenants": [
                    {"tenant": "A", "quota_gpus": 8, "node_ids": [0]},
                    {"tenant": "B", "quota_gpus": 8, "node_ids": [1]},
                ]
            },
            "power": {"drain_empty_nodes": False},
            "checkpoint": {"interval_ms": None},
            "policy": {"name": "throughput-greedy"},
            "events": [{**EVENT, "target_w": 2_400}],
            "horizon_ms": 40_000_000,
        }
    )
    return SweepConfig.model_validate(
        {
            "base": base,
            "seeds": [0, 1],
            "grid": grid or {"policy.name": ["throughput-greedy", "fairdr"]},
        }
    )


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    (root / "slice.csv").write_text(SLICE, encoding="utf-8", newline="")
    monkeypatch.setattr(sweep, "checkout", lambda: (root, COMMIT, LOCK))
    return root


def _index(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _files(folder: Path) -> dict[str, bytes]:
    files = {path.name: path.read_bytes() for path in sorted(folder.iterdir())}
    manifest = json.loads(files.pop("manifest.json"))
    manifest.pop("wall_time_ns")
    files["manifest.json"] = json.dumps(manifest, sort_keys=True).encode()
    return files


def test_parallel_and_serial_sweeps_write_identical_runs(data: Path, tmp_path: Path) -> None:
    serial = run_sweep(_sweep(), tmp_path / "serial", workers=1, data_root=data)
    parallel = run_sweep(_sweep(), tmp_path / "parallel", workers=2, data_root=data)
    assert serial.name == parallel.name
    rows = _index(serial)
    assert [row["status"] for row in rows] == ["done"] * 4
    assert sorted((row["root_seed"], row["policy"]) for row in rows) == [
        ("0", "fairdr"),
        ("0", "throughput-greedy"),
        ("1", "fairdr"),
        ("1", "throughput-greedy"),
    ]
    assert [row["run_id"] for row in rows] == sorted(row["run_id"] for row in rows)
    strip = [{k: v for k, v in row.items() if k != "wall_time_ns"} for row in rows]
    assert strip == [
        {k: v for k, v in row.items() if k != "wall_time_ns"} for row in _index(parallel)
    ]
    for row in rows:
        assert _files(serial.parent / row["folder"]) == _files(parallel.parent / row["folder"])
        manifest = json.loads((serial.parent / row["folder"] / "manifest.json").read_text())
        assert manifest["identity"]["run_id"] == row["run_id"]
        assert manifest["configuration"]["sweep_sha256"] == row["sweep_sha256"]
        assert manifest["attribution"] == {"status": "not_computed"}


def test_a_run_matches_the_single_run_driver(data: Path, tmp_path: Path) -> None:
    index = run_sweep(_sweep(), tmp_path / "out", workers=1, data_root=data)
    row = next(r for r in _index(index) if (r["root_seed"], r["policy"]) == ("1", "fairdr"))
    config = next(c for c in _sweep().expand() if (c.root_seed, c.policy.name) == (1, "fairdr"))
    jobs = sweep.HeliosSliceAdapter.for_config(config).load(data / "slice.csv", root_seed=1)
    events = tuple(CurtailmentEvent(**event.model_dump()) for event in config.events)
    prepared = single.prepare(
        config, jobs, events, provenance=single.Provenance(COMMIT, LOCK, SLICE.encode())
    )
    assert prepared.identity.run_id == row["run_id"]
    assert single.simulate(prepared).final_digest.hex() == row["final_digest"]


def test_an_interrupted_sweep_resumes_without_rerunning_stored_runs(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    first = _index(run_sweep(_sweep(), out, workers=1, data_root=data))
    removed = first[2]["folder"]
    for path in (out / removed).iterdir():
        path.unlink()
    (out / removed).rmdir()
    executed: list[str] = []
    original = sweep._execute

    def counting(run: sweep.PlannedRun, root: Path, attribution: Attribution | None) -> str:
        executed.append(run.run_id)
        return original(run, root, attribution)

    monkeypatch.setattr(sweep, "_execute", counting)
    again = _index(run_sweep(_sweep(), out, workers=1, data_root=data))
    assert executed == [first[2]["run_id"]]
    assert [r["final_digest"] for r in again] == [r["final_digest"] for r in first]


def test_failures_are_indexed_and_a_rerun_completes_them(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    original = sweep.simulate

    def flaky(prepared: single.PreparedRun) -> single.RunResult:
        if prepared.config.root_seed == 1:
            raise ValueError("boom")
        return original(prepared)

    monkeypatch.setattr(sweep, "simulate", flaky)
    with pytest.raises(SweepFailedError) as caught:
        run_sweep(_sweep(), out, workers=1, data_root=data)
    rows = _index(caught.value.index)
    assert sorted((r["root_seed"], r["status"]) for r in rows) == [
        ("0", "done"),
        ("0", "done"),
        ("1", "failed"),
        ("1", "failed"),
    ]
    assert {r["error"] for r in rows if r["status"] == "failed"} == {"ValueError: boom"}
    monkeypatch.setattr(sweep, "simulate", original)
    index = run_sweep(_sweep(), out, workers=1, data_root=data)
    assert index == caught.value.index
    assert {r["status"] for r in _index(index)} == {"done"}


def test_attribution_exports_and_settings_must_match_on_resume(data: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    hour = with_window(_sweep(), 3_600_000)
    index = run_sweep(hour, out, workers=2, data_root=data, attribution=Attribution(0))
    for row in _index(index):
        folder = out / row["folder"]
        assert {"attributions.csv", "placebos.csv", "windows.csv"} <= {
            path.name for path in folder.iterdir()
        }
        assert (row["attribution"], row["window_ms"], row["placebo_k"]) == (
            "provided",
            "3600000",
            "0",
        )
        windows = _index(folder / "windows.csv")
        assert [(w["event_id"], w["cut_ms"], w["window_end_ms"]) for w in windows] == [
            ("1", "600000", "6000000")
        ]
    with pytest.raises(ValueError, match="attribution"):
        run_sweep(hour, out, workers=1, data_root=data)


def test_the_default_window_runs_to_the_horizon_and_enters_no_identity(
    data: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    index = run_sweep(_sweep(), out, workers=1, data_root=data, attribution=Attribution(0))
    for row in _index(index):
        assert (row["attribution"], row["window_ms"]) == ("provided", "")
        manifest = json.loads((out / row["folder"] / "manifest.json").read_text("utf-8"))
        assert manifest["attribution"]["window_ms"] is None
        assert manifest["configuration"]["attribution"] == {"window_ms": None}
        stored = load_run(out / row["folder"]).attribution
        assert stored is not None and stored.window_ms is None
        windows = _index(out / row["folder"] / "windows.csv")
        # One event: its window runs from the notice to the horizon, never clipped.
        assert [(w["window_end_ms"], w["clipped"]) for w in windows] == [("40000000", "false")]

    def planned(sweep_config: SweepConfig, *, reference: bool = False) -> tuple[Any, ...]:
        return plan(
            sweep_config,
            git_commit=COMMIT,
            lockfile=LOCK,
            workload_sha256=lambda _: "b" * 64,
            reference=reference,
        )

    # A fixed window enters each run's identity (and the sweep digest); a reference run has
    # no events and so no window, which stays out of its canonical configuration.
    hour = with_window(_sweep(), 3_600_000)
    default_ids = {run.run_id for run in planned(_sweep())}
    assert default_ids.isdisjoint(run.run_id for run in planned(hour))
    for run in planned(hour, reference=True):
        assert run.config.attribution.window_ms == 3_600_000
        assert b'"attribution"' not in canonical_config(run.config)
    assert with_window(hour, 3_600_000) == hour
    with pytest.raises(ValueError, match="already sets"):
        with_window(hour, 7_200_000)
    with pytest.raises(ValueError, match="grid already varies"):
        with_window(_sweep(**{"attribution.window_ms": [None, 3_600_000]}), 3_600_000)


def test_calendars_bind_each_seed_and_references_have_none(data: Path, tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        "seed,event_id,notice_ms,start_ms,end_ms,target_w\n"
        "1,1,600000,1200000,2400000,2000\n"
        "0,1,600000,1200000,2400000,2600\n",
        encoding="utf-8",
    )
    calendar = load_calendar(path)
    assert calendar[0] == (CurtailmentEvent(1, 600_000, 1_200_000, 2_400_000, 2_600),)
    runs = plan(
        _sweep(),
        git_commit=COMMIT,
        lockfile=LOCK,
        workload_sha256=lambda _: "b" * 64,
        calendar=calendar,
    )
    assert {(r.config.root_seed, r.config.events[0].target_w) for r in runs} == {
        (0, 2_600),
        (1, 2_000),
    }
    references = plan(
        _sweep(),
        git_commit=COMMIT,
        lockfile=LOCK,
        workload_sha256=lambda _: "b" * 64,
        reference=True,
    )
    assert all(r.events == () and r.config.events == () for r in references)
    with pytest.raises(ValueError, match="seed 1"):
        plan(
            _sweep(),
            git_commit=COMMIT,
            lockfile=LOCK,
            workload_sha256=lambda _: "b" * 64,
            calendar={0: calendar[0]},
        )


def test_prediction_scenarios_materialize_per_run_and_match_the_single_run_driver(
    data: Path, tmp_path: Path
) -> None:
    grid = _sweep(**{"workload.prediction_error": ["0", "0.25"]})
    # One worker, so both scenarios of a seed go through the same process's job cache.
    index = run_sweep(grid, tmp_path / "out", workers=1, data_root=data)
    rows = _index(index)
    assert [row["status"] for row in rows] == ["done"] * 4
    predictions: dict[tuple[int, str], list[int]] = {}
    for config in grid.expand():
        jobs = sweep.HeliosSliceAdapter.for_config(config).load(
            data / "slice.csv", root_seed=config.root_seed
        )
        events = tuple(CurtailmentEvent(**event.model_dump()) for event in config.events)
        prepared = single.prepare(
            config, jobs, events, provenance=single.Provenance(COMMIT, LOCK, SLICE.encode())
        )
        (row,) = (r for r in rows if r["run_id"] == prepared.identity.run_id)
        assert single.simulate(prepared).final_digest.hex() == row["final_digest"]
        level = str(config.workload.prediction_error)
        predictions[(config.root_seed, level)] = [job.predicted_service_ms for job in jobs]
        manifest = json.loads((index.parent / row["folder"] / "manifest.json").read_text())
        assert manifest["predictions"]["scenario"]["prediction_error"] == level
    # The cache must not hand one scenario's predictions to another.
    for seed in (0, 1):
        assert predictions[(seed, "0")] != predictions[(seed, "0.25")]


def test_a_workload_changed_after_planning_is_rejected(data: Path, tmp_path: Path) -> None:
    (run,) = plan(
        _sweep(**{"policy.name": ["fairdr"]}).model_copy(update={"seeds": (0,)}),
        git_commit=COMMIT,
        lockfile=LOCK,
        workload_sha256=lambda _: "b" * 64,
    )
    sweep._initialize(COMMIT, LOCK, data)
    with pytest.raises(ValueError, match="changed"):
        sweep._execute(run, tmp_path / "out", None)


def test_a_checkout_that_changes_during_the_sweep_invalidates_it(
    data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter([(data, COMMIT, LOCK), (data, "c" * 40, LOCK)])
    monkeypatch.setattr(sweep, "checkout", lambda: next(answers))
    with pytest.raises(ValueError, match="checkout changed"):
        run_sweep(_sweep(), tmp_path / "out", workers=1, data_root=data)


def test_reference_draws_travel_with_each_run_and_enter_no_identity(
    data: Path, tmp_path: Path
) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        "seed,event_id,notice_ms,start_ms,end_ms,P_ref,target_w\n"
        "1,1,600000,1200000,2400000,2700,2000\n"
        "0,1,600000,1200000,2400000,3400,2600\n",
        encoding="utf-8",
    )
    calendar = load_calendar(path)
    draws = load_reference_draws(path)
    assert draws == {0: {1: 3_400}, 1: {1: 2_700}}
    grid = {"policy.name": ["throughput-greedy", "horizon-planner"]}

    def planned(with_draws: bool) -> tuple[sweep.PlannedRun, ...]:
        return plan(
            _sweep(**grid),
            git_commit=COMMIT,
            lockfile=LOCK,
            workload_sha256=lambda _: "b" * 64,
            calendar=calendar,
            reference_draws=draws if with_draws else None,
        )

    runs = planned(True)
    assert {(r.config.root_seed, r.config.policy.name, r.reference_draws) for r in runs} == {
        (0, "throughput-greedy", ((1, 3_400),)),
        (0, "horizon-planner", ((1, 3_400),)),
        (1, "throughput-greedy", ((1, 2_700),)),
        (1, "horizon-planner", ((1, 2_700),)),
    }
    # The forecast needs every event's draw; the identities do not depend on the draws.
    with pytest.raises(ValueError, match="P_ref"):
        planned(False)

    def greedy(with_draws: bool) -> set[str]:
        return {
            r.run_id
            for r in plan(
                _sweep(**{"policy.name": ["throughput-greedy"]}),
                git_commit=COMMIT,
                lockfile=LOCK,
                workload_sha256=lambda _: "b" * 64,
                calendar=calendar,
                reference_draws=draws if with_draws else None,
            )
        }

    assert greedy(True) == greedy(False)
    no_column = tmp_path / "plain.csv"
    no_column.write_text(
        "seed,event_id,notice_ms,start_ms,end_ms,target_w\n0,1,600000,1200000,2400000,2600\n",
        encoding="utf-8",
    )
    assert load_reference_draws(no_column) == {}


def test_the_forecast_arm_runs_with_its_reference_draws(data: Path, tmp_path: Path) -> None:
    path = tmp_path / "events.csv"
    path.write_text(
        "seed,event_id,notice_ms,start_ms,end_ms,P_ref,target_w\n"
        "0,1,600000,1200000,2400000,3400,2600\n"
        "1,1,600000,1200000,2400000,3400,2600\n",
        encoding="utf-8",
    )
    index = run_sweep(
        _sweep(**{"policy.name": ["horizon-planner"]}),
        tmp_path / "out",
        workers=1,
        calendar=load_calendar(path),
        reference_draws=load_reference_draws(path),
    )
    assert {row["status"] for row in _index(index)} == {"done"}
