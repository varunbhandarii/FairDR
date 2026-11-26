"""The calibration command matches zero-event references and keeps events inside the horizon."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from fairdr.config import RunConfig
from fairdr.workload.events import (
    DAY_MS,
    DEPTH_PERCENT,
    HOUR_MS,
    CalendarSpec,
    write_calibrated_events_csv,
)
from scripts.calibrate_events import calibrate, depth_basis_points, main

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


def setup(
    tmp_path: Path,
    document: dict[str, Any],
    seeds: Iterable[int] = (0, 1),
    power_w: int = 200000,
) -> Path:
    slice_bytes = b"job_id\n1\n"
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "jobs.csv").write_bytes(slice_bytes)
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    config = RunConfig.model_validate(document)
    for seed in seeds:
        write_reference(tmp_path / "references", config, seed, slice_bytes, power_w=power_w)
    return path


def run(
    tmp_path: Path,
    path: Path,
    spec: CalendarSpec = SAMPLE,
    *,
    seeds: int = 2,
    first_seed: int = 0,
    depth: int | Decimal | str = 25,
) -> Any:
    return calibrate(
        path,
        tmp_path / "references",
        spec,
        date(2020, 9, 21),
        seeds,
        depth,
        root=tmp_path,
        first_seed=first_seed,
    )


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


def test_a_seed_range_gives_the_rows_of_the_full_range_that_contains_it(tmp_path: Path) -> None:
    path = setup(tmp_path, DOCUMENT, range(6))
    full = run(tmp_path, path, seeds=6)
    part = run(tmp_path, path, seeds=3, first_seed=3)
    assert [event.seed for event in part] == [3, 3, 4, 4, 5, 5]
    assert part == tuple(event for event in full if event.seed >= 3)
    write_calibrated_events_csv(full, tmp_path / "full.csv")
    write_calibrated_events_csv(part, tmp_path / "part.csv")
    full_lines = (tmp_path / "full.csv").read_bytes().splitlines(keepends=True)
    part_lines = (tmp_path / "part.csv").read_bytes().splitlines(keepends=True)
    assert part_lines == [full_lines[0], *full_lines[7:]]
    # The default first seed is 0, so --seeds alone keeps its meaning.
    assert run(tmp_path, path, seeds=3) == full[:6]
    # A seed without its reference is refused, never skipped.
    with pytest.raises(ValueError, match="seed 6; found 0"):
        run(tmp_path, path, seeds=2, first_seed=5)
    with pytest.raises(ValueError, match="nonnegative"):
        run(tmp_path, path, first_seed=-1)


def test_a_seed_range_still_needs_references_with_the_same_arrival_shake(tmp_path: Path) -> None:
    path = setup(tmp_path, DOCUMENT, range(4))
    shaken = {**DOCUMENT, "workload": {"arrival_shake": True}}
    path.write_text(yaml.safe_dump(shaken), encoding="utf-8")
    with pytest.raises(ValueError, match="seed 2; found 0"):
        run(tmp_path, path, first_seed=2, depth="23.8")
    config = RunConfig.model_validate(shaken)
    slice_bytes = (tmp_path / "data" / "jobs.csv").read_bytes()
    for seed in (2, 3):
        write_reference(tmp_path / "references", config, seed, slice_bytes, None, "shaken", 300000)
    events = run(tmp_path, path, first_seed=2, depth="23.8")
    assert [event.reference_power_w for event in events] == [300002, 50000, 300003, 50000]
    assert {event.reference_run_id for event in events} == {"shaken-2", "shaken-3"}
    # Seeds 0 and 1 have unshaken references only.
    with pytest.raises(ValueError, match="seed 0; found 0"):
        run(tmp_path, path, seeds=4, depth="23.8")


@pytest.mark.parametrize("depth", ["23.8", "23.80", "23.800", Decimal("23.8"), Decimal("23.80")])
def test_a_depth_off_the_grid_gives_the_exact_target(tmp_path: Path, depth: str | Decimal) -> None:
    # 23.8 percent, the 2-hour duration-scaled depth, leaves 7620/10000 of P_ref:
    # 123,457 W gives 94,074.234 and 123,458 W gives 94,074.996, both floored to 94,074;
    # 50,000 W gives 38,100 exactly.
    events = run(tmp_path, setup(tmp_path, DOCUMENT, power_w=123457), depth=depth)
    assert [event.reference_power_w for event in events] == [123457, 50000, 123458, 50000]
    assert [event.target_w for event in events] == [94074, 38100, 94074, 38100]


def test_a_depth_with_hundredths_gives_the_exact_target(tmp_path: Path) -> None:
    # 18.75 percent lies between two permille steps: 8125/10000 of 200,001 W is
    # 162,500.8125, floored to 162,500; of 50,000 W it is 40,625 exactly.
    events = run(tmp_path, setup(tmp_path, DOCUMENT), depth="18.75")
    assert [event.target_w for event in events] == [162500, 40625, 162500, 40625]


HEADER = "seed,event_id,notice_ms,start_ms,end_ms,P_ref,target_w,reference_run_id\n"
SAMPLE_TIMES = ((1, 52_200_000, 54_000_000, 68_400_000), (2, 138_600_000, 140_400_000, 154_800_000))


@pytest.mark.parametrize("depth", DEPTH_PERCENT)
def test_grid_depths_write_the_bytes_of_the_permille_rule(tmp_path: Path, depth: int) -> None:
    path = setup(tmp_path, DOCUMENT)
    expected = HEADER
    for seed in (0, 1):
        powers = (200000 + seed, 50000)
        for (event_id, notice, start, end), power in zip(SAMPLE_TIMES, powers, strict=True):
            # The rule before depths off the grid: floor(P_ref * (1000 - 10 d) / 1000).
            target = power * (1000 - 10 * depth) // 1000
            expected += f"{seed},{event_id},{notice},{start},{end},{power},{target},"
            expected += f"reference-{seed}\n"
    for spelling in (depth, str(depth), f"{depth}.00", Decimal(depth)):
        output = tmp_path / f"events-{spelling}.csv"
        write_calibrated_events_csv(run(tmp_path, path, depth=spelling), output)
        assert output.read_bytes() == expected.encode("utf-8")


def test_depths_are_read_exactly_or_refused() -> None:
    assert depth_basis_points(25) == 2500
    assert depth_basis_points("23.8") == 2380
    assert depth_basis_points("18.75") == 1875
    assert depth_basis_points(Decimal("21.2")) == 2120
    assert depth_basis_points("0.01") == 1
    assert depth_basis_points("99.99") == 9999
    refused = ("23.805", "0", "0.00", "100", "-5", "1e1", "nan", " 25", "25.", ".5", "\u0662\u0665")
    for text in refused:
        with pytest.raises(ValueError):
            depth_basis_points(text)
    with pytest.raises(ValueError):
        depth_basis_points(Decimal("23.805"))
    with pytest.raises(TypeError, match="float"):
        depth_basis_points(23.8)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        depth_basis_points(True)


def test_the_command_refuses_a_depth_it_cannot_read_exactly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["--config", str(tmp_path / "run.yaml"), "--depth-percent"]
    with pytest.raises(SystemExit) as raised:
        main([*arguments, "23.805"])
    assert raised.value.code == 2
    assert "at most two decimals" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*arguments, "100"])
    assert "strictly between 0 and 100" in capsys.readouterr().err
