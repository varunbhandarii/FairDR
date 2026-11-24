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


def write_reference(references: Path, config: RunConfig, seed: int, slice_bytes: bytes) -> None:
    folder = references / f"reference-{seed}"
    folder.mkdir(parents=True)
    configuration = config.model_copy(update={"root_seed": seed}).model_dump(mode="json")
    manifest = {
        "configuration": configuration,
        "identity": {
            "run_id": f"run-{seed}",
            "inputs_sha256": hashlib.sha256(slice_bytes).hexdigest(),
        },
    }
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (folder / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n"
        f"1,0,100000,{200000 + seed}\n"
        f"2,{DAY_MS + 14 * HOUR_MS},{200000 + seed},50000\n",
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
