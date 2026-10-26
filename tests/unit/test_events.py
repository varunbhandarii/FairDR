import csv
from dataclasses import dataclass

import pytest

from fairdr.workload.events import (
    CalibratedEvent,
    calibrate_targets,
    daily_calendar,
    reference_power_at,
    target_from_reference,
    write_calibrated_events_csv,
)


@dataclass(frozen=True)
class FakeTransition:
    time_ms: int
    record_id: int
    power_after_w: int


def test_two_day_calendar():
    events = daily_calendar(
        start_day=0,
        end_day=2,
        start_hour=14,
        duration_hours=3,
        notice_minutes=30,
    )

    assert len(events) == 2

    assert (
        events[0].event_id,
        events[0].notice_ms,
        events[0].start_ms,
        events[0].end_ms,
    ) == (1, 48_600_000, 50_400_000, 61_200_000)

    assert (
        events[1].event_id,
        events[1].notice_ms,
        events[1].start_ms,
        events[1].end_ms,
    ) == (2, 135_000_000, 136_800_000, 147_600_000)


def test_invalid_day_range():
    with pytest.raises(ValueError):
        daily_calendar(2, 1, 14, 3, 30)


def test_negative_notice():
    with pytest.raises(ValueError):
        daily_calendar(0, 1, 0, 3, 30)


def test_overlapping_events():
    with pytest.raises(ValueError):
        daily_calendar(0, 2, 14, 24, 30)


def test_target_calibration_25_percent():
    assert target_from_reference(100_000, 250) == 75_000


def test_target_calibration_rounds_down():
    assert target_from_reference(101, 250) == 75


def test_target_calibration_zero_depth():
    assert target_from_reference(100_000, 0) == 100_000


def test_target_calibration_full_depth():
    assert target_from_reference(100_000, 1000) == 0


def test_invalid_reference_power():
    with pytest.raises(ValueError):
        target_from_reference(-100, 250)


def test_invalid_depth():
    with pytest.raises(ValueError):
        target_from_reference(100_000, 1001)


def test_reference_power_uses_last_prior_transition():
    transitions = [
        FakeTransition(time_ms=100, record_id=1, power_after_w=900),
        FakeTransition(time_ms=200, record_id=2, power_after_w=800),
        FakeTransition(time_ms=300, record_id=3, power_after_w=700),
    ]

    assert reference_power_at(transitions, 250, 1000) == 800


def test_reference_power_excludes_start_timestamp():
    transitions = [
        FakeTransition(time_ms=100, record_id=1, power_after_w=900),
        FakeTransition(time_ms=200, record_id=2, power_after_w=800),
    ]

    assert reference_power_at(transitions, 200, 1000) == 900


def test_reference_power_falls_back_to_initial():
    transitions = [
        FakeTransition(time_ms=300, record_id=1, power_after_w=700),
    ]

    assert reference_power_at(transitions, 200, 1000) == 1000


def test_reference_power_handles_unsorted_transitions():
    transitions = [
        FakeTransition(time_ms=300, record_id=3, power_after_w=700),
        FakeTransition(time_ms=100, record_id=1, power_after_w=900),
        FakeTransition(time_ms=200, record_id=2, power_after_w=800),
    ]

    assert reference_power_at(transitions, 250, 1000) == 800


def test_calibrate_targets():
    calendar = daily_calendar(0, 2, 14, 3, 30)

    def fake_reference_runner(seed):
        transitions = [
            FakeTransition(
                time_ms=40_000_000,
                record_id=1,
                power_after_w=100_000 + seed * 1000,
            ),
            FakeTransition(
                time_ms=120_000_000,
                record_id=2,
                power_after_w=80_000 + seed * 1000,
            ),
        ]
        return transitions, 50_000, f"reference-{seed}"

    results = calibrate_targets(
        calendar,
        seeds=range(2),
        reference_runner=fake_reference_runner,
        depth_permille=250,
    )

    assert len(results) == 4

    assert results[0].reference_power_w == 100_000
    assert results[0].target_w == 75_000

    assert results[1].reference_power_w == 80_000
    assert results[1].target_w == 60_000

    assert results[2].reference_power_w == 101_000
    assert results[2].target_w == 75_750

    assert results[3].reference_power_w == 81_000
    assert results[3].target_w == 60_750

    assert results[0].reference_run_id == "reference-0"


def test_write_calibrated_events_csv(tmp_path):
    events = [
        CalibratedEvent(
            seed=0,
            event_id=1,
            notice_ms=48_600_000,
            start_ms=50_400_000,
            end_ms=61_200_000,
            reference_power_w=100_000,
            target_w=75_000,
            reference_run_id="reference-0",
        )
    ]

    output = tmp_path / "events_test.csv"

    write_calibrated_events_csv(events, output)

    assert output.exists()

    with output.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 1
    assert rows[0]["seed"] == "0"
    assert rows[0]["P_ref"] == "100000"
    assert rows[0]["target_w"] == "75000"
    assert rows[0]["reference_run_id"] == "reference-0"
