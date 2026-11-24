"""Event calendars: two weekday clusters placed by date, sweep grids and reference calibration."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from fairdr.workload.events import (
    DAY_MS,
    HOUR_MS,
    MINUTE_MS,
    CalendarSpec,
    cluster_calendar,
    event_days,
    sweep_grid,
)

FULL_START = date(2020, 9, 1)
FULL_HORIZON_MS = 26 * DAY_MS
SAMPLE_START = date(2020, 9, 21)
SAMPLE_HORIZON_MS = 782_508_000
SAMPLE = CalendarSpec(
    frequency=2,
    cluster_starts=(date(2020, 9, 21), date(2020, 9, 22)),
    first_day=date(2020, 9, 21),
)


def days(frequency: int) -> list[int]:
    return [day.day for day in event_days(CalendarSpec(frequency=frequency))]


def test_anchor_is_six_weekday_events_from_15_to_19_with_30_minutes_notice() -> None:
    events = cluster_calendar(CalendarSpec(), FULL_START, FULL_HORIZON_MS)
    assert days(6) == [8, 9, 10, 15, 16, 17]
    assert [event.event_id for event in events] == [1, 2, 3, 4, 5, 6]
    first = 7 * DAY_MS + 15 * HOUR_MS
    assert (events[0].notice_ms, events[0].start_ms, events[0].end_ms) == (
        first - 30 * MINUTE_MS,
        first,
        first + 4 * HOUR_MS,
    )
    assert [event.start_ms for event in events] == [
        (day - 1) * DAY_MS + 15 * HOUR_MS for day in (8, 9, 10, 15, 16, 17)
    ]


def test_frequencies_nest_in_two_clusters_of_consecutive_weekdays() -> None:
    assert days(2) == [8, 15]
    assert days(4) == [8, 9, 15, 16]
    assert days(10) == [8, 9, 10, 11, 14, 15, 16, 17, 18, 21]
    for smaller, larger in ((2, 4), (4, 6), (6, 10)):
        assert set(days(smaller)) <= set(days(larger))


def test_every_grid_cell_is_valid_for_the_full_window() -> None:
    assert len(sweep_grid()) == 400
    for cell in sweep_grid():
        spec = CalendarSpec(
            frequency=cell.frequency,
            duration_hours=cell.duration_hours,
            notice_minutes=cell.notice_minutes,
        )
        events = cluster_calendar(spec, FULL_START, FULL_HORIZON_MS)
        assert len(events) == cell.frequency
        for event in events:
            day = FULL_START + timedelta(days=event.start_ms // DAY_MS)
            assert day.weekday() < 5
            assert date(2020, 9, 8) <= day < date(2020, 9, 23)
            assert event.start_ms % DAY_MS == 15 * HOUR_MS
            assert event.start_ms - event.notice_ms == cell.notice_minutes * MINUTE_MS
            assert event.end_ms - event.start_ms == cell.duration_hours * HOUR_MS
            assert 0 <= event.notice_ms and event.end_ms < FULL_HORIZON_MS
        assert all(a.end_ms <= b.notice_ms for a, b in zip(events, events[1:], strict=False))


def test_weekdays_and_offsets_come_from_the_window_start_date() -> None:
    later = cluster_calendar(CalendarSpec(), date(2020, 9, 7), FULL_HORIZON_MS)
    anchor = cluster_calendar(CalendarSpec(), FULL_START, FULL_HORIZON_MS)
    assert [event.start_ms for event in later] == [event.start_ms - 6 * DAY_MS for event in anchor]
    with pytest.raises(ValueError, match="not a weekday"):
        event_days(replace(CalendarSpec(), cluster_starts=(date(2020, 9, 12), date(2020, 9, 15))))


def test_the_run_horizon_not_the_window_length_bounds_events() -> None:
    long = replace(SAMPLE, duration_hours=10)
    events = cluster_calendar(long, SAMPLE_START, SAMPLE_HORIZON_MS)
    assert events[-1].end_ms == DAY_MS + 25 * HOUR_MS
    with pytest.raises(ValueError, match="horizon"):
        cluster_calendar(long, SAMPLE_START, 2 * DAY_MS)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (CalendarSpec(frequency=3), "even frequency"),
        (CalendarSpec(frequency=0), "even frequency"),
        (CalendarSpec(frequency=12), "overlap"),
        (replace(CalendarSpec(), cluster_starts=(date(2020, 9, 1), date(2020, 9, 15))), "fall"),
        (CalendarSpec(frequency=10, end_before=date(2020, 9, 21)), "fall"),
        (CalendarSpec(start_hour=24), "timing"),
        (CalendarSpec(duration_hours=0), "timing"),
    ],
)
def test_invalid_calendars_are_rejected(spec: CalendarSpec, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        cluster_calendar(spec, FULL_START, FULL_HORIZON_MS)


def test_notice_before_the_window_start_is_rejected() -> None:
    with pytest.raises(ValueError, match="notice before the window"):
        cluster_calendar(replace(SAMPLE, start_hour=0, notice_minutes=30), SAMPLE_START, 10**9)


def test_overlapping_notice_to_end_intervals_are_rejected() -> None:
    late = replace(SAMPLE, start_hour=20, duration_hours=23, notice_minutes=120)
    with pytest.raises(ValueError, match="overlap"):
        cluster_calendar(late, SAMPLE_START, SAMPLE_HORIZON_MS)


def test_targets_use_reference_power_before_each_event() -> None:
    from dataclasses import dataclass

    from fairdr.workload.events import EventTime, calibrate_targets

    @dataclass(frozen=True)
    class Transition:
        time_ms: int
        record_id: int
        power_after_w: int

    calendar = (
        EventTime(
            event_id=1,
            notice_ms=9000,
            start_ms=10000,
            end_ms=20000,
        ),
    )

    def reference_runner(seed: int):
        transitions = [
            Transition(5000, 1, 100000),
            Transition(10000, 2, 90000),
        ]
        return transitions, 80000, f"reference-seed-{seed}"

    results = calibrate_targets(
        calendar=calendar,
        seeds=range(2),
        reference_runner=reference_runner,
        depth_permille=250,
    )

    assert len(results) == 2
    assert [event.seed for event in results] == [0, 1]
    assert all(event.reference_power_w == 100000 for event in results)
    assert all(event.target_w == 75000 for event in results)
    assert [event.reference_run_id for event in results] == [
        "reference-seed-0",
        "reference-seed-1",
    ]


def test_reference_loader_rejects_incompatible_horizon(tmp_path):
    """Reject reference runs whose horizon differs from the expected one."""
    import json

    import pytest

    from scripts.calibrate_events import load_reference

    run_dir = tmp_path / "reference" / "run_001"
    run_dir.mkdir(parents=True)

    manifest = {
        "configuration": {
            "root_seed": 0,
            "events": {},
            "horizon_ms": 782508000,
        },
        "identity": {"run_id": "test-reference"},
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,100000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatible zero-event reference"):
        load_reference(
            seed=0,
            root=tmp_path / "reference",
            expected_horizon_ms=26 * 86_400_000,
        )


def test_reference_loader_rejects_wrong_topology(tmp_path):
    """A matching seed and horizon must not bypass topology validation."""
    import json

    import pytest

    from scripts.calibrate_events import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "wrong_topology"
    run_dir.mkdir(parents=True)

    expected_configuration = {
        "workload_path": "data/interim/venus_full.csv",
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 16, "node_ids": [0, 1]}],
        },
        "policy": {"name": "throughput-greedy"},
        "power": {},
        "checkpoint": {},
        "engine": {},
    }

    actual_configuration = {
        **expected_configuration,
        "root_seed": 0,
        "horizon_ms": 26 * 86_400_000,
        "events": [],
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 8, "node_ids": [0]}],
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "configuration": actual_configuration,
                "identity": {"run_id": "wrong-topology-run"},
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,100000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatible zero-event reference"):
        load_reference(
            seed=0,
            root=reference_root,
            expected_horizon_ms=26 * 86_400_000,
            expected_configuration=expected_configuration,
        )


def test_reference_loader_rejects_wrong_workload_hash(tmp_path):
    """Reject a reference whose workload hash does not match."""
    import json

    import pytest

    from scripts.calibrate_events import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "wrong_hash"
    run_dir.mkdir(parents=True)

    expected_configuration = {
        "workload_path": "data/interim/venus_full.csv",
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 16, "node_ids": [0, 1]}],
        },
        "policy": {"name": "throughput-greedy"},
        "power": {},
        "checkpoint": {},
        "engine": {},
    }

    actual_configuration = {
        **expected_configuration,
        "root_seed": 0,
        "horizon_ms": 26 * 86_400_000,
        "events": [],
    }

    manifest = {
        "configuration": actual_configuration,
        "identity": {
            "run_id": "wrong-hash-run",
            "inputs_sha256": "0" * 64,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,100000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatible zero-event reference"):
        load_reference(
            seed=0,
            root=reference_root,
            expected_horizon_ms=26 * 86_400_000,
            expected_configuration=expected_configuration,
            expected_inputs_sha256="a" * 64,
        )


def test_reference_loader_accepts_valid_reference(tmp_path):
    """Load a reference with matching seed, horizon, config and hash."""
    import json

    from scripts.calibrate_events import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "valid_reference"
    run_dir.mkdir(parents=True)

    expected_configuration = {
        "workload_path": "data/interim/venus_full.csv",
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 16, "node_ids": [0, 1]}],
        },
        "policy": {"name": "throughput-greedy"},
        "power": {},
        "checkpoint": {},
        "engine": {},
    }

    manifest = {
        "configuration": {
            **expected_configuration,
            "root_seed": 0,
            "horizon_ms": 26 * 86_400_000,
            "events": [],
        },
        "identity": {
            "run_id": "valid-reference-run",
            "inputs_sha256": "a" * 64,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,95000\n2,3600000,95000,90000\n",
        encoding="utf-8",
    )

    transitions, initial_power, run_id = load_reference(
        seed=0,
        root=reference_root,
        expected_horizon_ms=26 * 86_400_000,
        expected_configuration=expected_configuration,
        expected_inputs_sha256="a" * 64,
    )

    assert initial_power == 100000
    assert run_id == "valid-reference-run"
    assert len(transitions) == 2
    assert transitions[0].power_after_w == 95000
    assert transitions[1].time_ms == 3600000
    assert transitions[1].power_after_w == 90000


def test_reference_loader_accepts_reference_without_expected_config(tmp_path):
    """A valid reference should load without an expected configuration."""
    import json

    from scripts.calibrate_events import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "valid_reference"
    run_dir.mkdir(parents=True)

    manifest = {
        "configuration": {
            "root_seed": 0,
            "events": [],
            "horizon_ms": 26 * 86_400_000,
        },
        "identity": {
            "run_id": "reference-seed-0",
            "inputs_sha256": "a" * 64,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,95000\n",
        encoding="utf-8",
    )

    transitions, initial_power, run_id = load_reference(
        seed=0,
        root=reference_root,
        expected_horizon_ms=26 * 86_400_000,
        expected_inputs_sha256="a" * 64,
    )

    assert initial_power == 100000
    assert run_id == "reference-seed-0"
    assert len(transitions) == 1
    assert transitions[0].power_after_w == 95000
