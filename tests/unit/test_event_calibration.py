"""The calibration command matches zero-event references and keeps events inside the horizon."""

import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import yaml

from fairdr.config import RunConfig
from fairdr.workload.events import DAY_MS, HOUR_MS, CalendarSpec
from scripts.calibrate_events import calibrate

SAMPLE = CalendarSpec(
    frequency=2,
    cluster_starts=(date(2020, 9, 21), date(2020, 9, 22)),
    first_day=date(2020, 9, 21),
)
DOCUMENT: dict[str, Any] = {
    "workload_path": "data/jobs.csv",
    "horizon_ms": 782_508_000,
    "topology": {"tenants": [{"tenant": "A", "quota_gpus": 16, "node_ids": [0, 1]}]},
    "power": {"drain_empty_nodes": False},
    "checkpoint": {"interval_ms": None},
    "policy": {"name": "throughput-greedy"},
}


def write_reference(
    references: Path,
    config: RunConfig,
    seed: int,
    slice_bytes: bytes,
    history: bytes | None = None,
    name: str = "reference",
    power_w: int = 200000,
) -> None:
    folder = references / f"{name}-{seed}"
    folder.mkdir(parents=True)
    configuration = config.model_copy(update={"root_seed": seed}).model_dump(mode="json")
    identity = {
        "run_id": f"{name}-{seed}",
        "inputs_sha256": hashlib.sha256(slice_bytes).hexdigest(),
    }
    if history is not None:
        identity["history_sha256"] = hashlib.sha256(history).hexdigest()
    manifest = {"configuration": configuration, "identity": identity}
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n"
        f"1,0,100000,{power_w + seed}\n"
        f"2,{DAY_MS + 14 * HOUR_MS},{power_w + seed},50000\n",
        encoding="utf-8",
    )


def setup(tmp_path: Path, document: dict[str, Any]) -> Path:
    slice_bytes = b"job_id\n1\n"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jobs.csv").write_bytes(slice_bytes)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    config = RunConfig.model_validate(document)
    for seed in (0, 1):
        write_reference(tmp_path / "references", config, seed, slice_bytes)
    return path


def run(tmp_path: Path, path: Path, spec: CalendarSpec = SAMPLE) -> Any:
    return calibrate(path, tmp_path / "references", spec, date(2020, 9, 21), 2, 25, root=tmp_path)


def test_a_window_shorter_than_the_run_horizon_calibrates_against_that_horizon(
    tmp_path: Path,
) -> None:
    spelled = RunConfig.model_validate(DOCUMENT).model_dump(mode="json")
    events = run(tmp_path, setup(tmp_path, spelled))
    assert [(event.seed, event.event_id) for event in events] == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert [event.reference_power_w for event in events] == [200000, 50000, 200001, 50000]
    assert [event.target_w for event in events] == [150000, 37500, 150000, 37500]
    assert events[0].start_ms == 15 * HOUR_MS


def test_events_past_the_run_horizon_are_rejected(tmp_path: Path) -> None:
    short = RunConfig.model_validate({**DOCUMENT, "horizon_ms": 2 * DAY_MS}).model_dump(mode="json")
    path = setup(tmp_path, short)
    with pytest.raises(ValueError, match="horizon"):
        run(tmp_path, path, replace(SAMPLE, duration_hours=10))


def test_a_minimal_configuration_matches_the_reference_it_produced(tmp_path: Path) -> None:
    path = setup(tmp_path, DOCUMENT)
    assert len(run(tmp_path, path)) == 4
    spelled = {**DOCUMENT, "policy": {"name": "throughput-greedy", "scoring": {"eta": 1.0}}}
    path.write_text(yaml.safe_dump(spelled), encoding="utf-8")
    assert len(run(tmp_path, path)) == 4


@pytest.mark.parametrize(
    "change",
    [
        {"topology": {"tenants": [{"tenant": "B", "quota_gpus": 16, "node_ids": [0, 1]}]}},
        {"policy": {"name": "fairdr"}},
        {"power": {"drain_empty_nodes": False, "host_w": 900}},
        {"horizon_ms": 782_508_001},
    ],
)
def test_references_with_other_settings_do_not_match(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    path = setup(tmp_path, DOCUMENT)
    path.write_text(yaml.safe_dump({**DOCUMENT, **change}), encoding="utf-8")
    with pytest.raises(ValueError, match="found 0"):
        run(tmp_path, path)


def test_references_of_another_workload_file_do_not_match(tmp_path: Path) -> None:
    path = setup(tmp_path, DOCUMENT)
    (tmp_path / "data" / "jobs.csv").write_bytes(b"job_id\n2\n")
    with pytest.raises(ValueError, match="found 0"):
        run(tmp_path, path)


def test_curtailed_unreadable_and_duplicate_references_are_handled(tmp_path: Path) -> None:
    path = setup(tmp_path, DOCUMENT)
    references = tmp_path / "references"
    manifest = json.loads((references / "reference-0" / "manifest.json").read_text("utf-8"))
    for name, configuration in {
        "curtailed": {**manifest["configuration"], "events": [{"event_id": 1}]},
        "unreadable": {**manifest["configuration"], "unknown_setting": 1},
    }.items():
        folder = references / name
        folder.mkdir()
        (folder / "manifest.json").write_text(
            json.dumps({**manifest, "configuration": configuration}), encoding="utf-8"
        )
        (folder / "transitions.csv").write_text("record_id\n", encoding="utf-8")
    assert len(run(tmp_path, path)) == 4
    duplicate = references / "duplicate"
    duplicate.mkdir()
    for name in ("manifest.json", "transitions.csv"):
        (duplicate / name).write_bytes((references / "reference-0" / name).read_bytes())
    with pytest.raises(ValueError, match="found 2"):
        run(tmp_path, path)


def test_a_shaken_configuration_calibrates_against_shaken_references_only(
    tmp_path: Path,
) -> None:
    path = setup(tmp_path, DOCUMENT)
    shaken = {**DOCUMENT, "workload": {"arrival_shake": True}}
    path.write_text(yaml.safe_dump(shaken), encoding="utf-8")
    with pytest.raises(ValueError, match="found 0"):
        run(tmp_path, path)
    config = RunConfig.model_validate(shaken)
    slice_bytes = (tmp_path / "data" / "jobs.csv").read_bytes()
    for seed in (0, 1):
        write_reference(tmp_path / "references", config, seed, slice_bytes, None, "shaken", 300000)
    # Each seed now has an unshaken and a shaken reference; each configuration finds its own.
    events = run(tmp_path, path)
    assert [event.reference_power_w for event in events] == [300000, 50000, 300001, 50000]
    path.write_text(yaml.safe_dump(DOCUMENT), encoding="utf-8")
    assert [event.reference_power_w for event in run(tmp_path, path)][::2] == [200000, 200001]


EASY = {**DOCUMENT, "engine": {"dispatch": "easy"}, "workload": {"scheduler_estimate": "recorded"}}
HISTORY = b"job_id,elapsed_ms,user_history_ms\n1,0,\n"
OTHER_HISTORY = b"job_id,elapsed_ms,user_history_ms\n1,0,60000\n"


def setup_easy(tmp_path: Path) -> Path:
    """EASY references for seeds 0 and 1 under two histories that differ in one estimate."""
    slice_bytes = b"job_id\n1\n"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jobs.csv").write_bytes(slice_bytes)
    (tmp_path / "data" / "jobs.scheduler.csv").write_bytes(HISTORY)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(EASY), encoding="utf-8")
    config = RunConfig.model_validate(EASY)
    for seed in (0, 1):
        write_reference(tmp_path / "references", config, seed, slice_bytes, HISTORY, "first")
        write_reference(
            tmp_path / "references", config, seed, slice_bytes, OTHER_HISTORY, "second", 300000
        )
    return path


def test_easy_references_that_differ_only_in_history_are_told_apart(tmp_path: Path) -> None:
    path = setup_easy(tmp_path)
    assert [event.reference_power_w for event in run(tmp_path, path)][:1] == [200000]
    (tmp_path / "data" / "jobs.scheduler.csv").write_bytes(OTHER_HISTORY)
    assert [event.reference_power_w for event in run(tmp_path, path)][:1] == [300000]
    (tmp_path / "data" / "jobs.scheduler.csv").write_bytes(HISTORY + b"2,0,\n")
    with pytest.raises(ValueError, match="found 0"):
        run(tmp_path, path)


def test_easy_references_need_the_history_file_and_the_same_estimate_rule(
    tmp_path: Path,
) -> None:
    path = setup_easy(tmp_path)
    limit = {**EASY, "workload": {"scheduler_estimate": "limit"}}
    path.write_text(yaml.safe_dump(limit), encoding="utf-8")
    with pytest.raises(ValueError, match="found 0"):
        run(tmp_path, path)
    path.write_text(yaml.safe_dump(DOCUMENT), encoding="utf-8")
    with pytest.raises(ValueError, match="found 0"):
        run(tmp_path, path)
    path.write_text(yaml.safe_dump(EASY), encoding="utf-8")
    (tmp_path / "data" / "jobs.scheduler.csv").unlink()
    with pytest.raises(ValueError, match="scheduler history file"):
        run(tmp_path, path)
