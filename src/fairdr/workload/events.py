"""Deterministic curtailment event calendars, sweep grids and reference calibration."""

import csv
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Protocol

DAY_MS = 86_400_000
HOUR_MS = 3_600_000
MINUTE_MS = 60_000


@dataclass(frozen=True, slots=True)
class EventTime:
    event_id: int
    notice_ms: int
    start_ms: int
    end_ms: int


def daily_calendar(
    start_day: int,
    end_day: int,
    start_hour: int,
    duration_hours: int,
    notice_minutes: int,
) -> tuple[EventTime, ...]:
    """Generate daily events over [start_day, end_day)."""

    if start_day < 0 or end_day <= start_day:
        raise ValueError("Invalid day range")

    if not 0 <= start_hour < 24:
        raise ValueError("Start hour must be between 0 and 23")

    if duration_hours <= 0:
        raise ValueError("Duration must be positive")

    if notice_minutes < 0:
        raise ValueError("Notice must be nonnegative")

    events = []

    for event_id, day in enumerate(range(start_day, end_day), start=1):
        start_ms = day * DAY_MS + start_hour * HOUR_MS
        notice_ms = start_ms - notice_minutes * MINUTE_MS
        end_ms = start_ms + duration_hours * HOUR_MS

        if notice_ms < 0:
            raise ValueError("Notice cannot occur before time zero")

        if events and notice_ms < events[-1].end_ms:
            raise ValueError("Event notice intervals must not overlap")

        events.append(
            EventTime(
                event_id=event_id,
                notice_ms=notice_ms,
                start_ms=start_ms,
                end_ms=end_ms,
            )
        )

    return tuple(events)


DEPTH_PERCENT = (5, 10, 15, 25, 40)
DURATION_HOURS = (1, 2, 4, 6, 10)
NOTICE_MINUTES = (0, 10, 30, 120)
FREQUENCIES = (2, 4, 6, 10)


@dataclass(frozen=True)
class CalendarSweep:
    depth_percent: int
    duration_hours: int
    notice_minutes: int
    frequency: int


def sweep_grid() -> tuple[CalendarSweep, ...]:
    return tuple(
        CalendarSweep(*values)
        for values in product(DEPTH_PERCENT, DURATION_HOURS, NOTICE_MINUTES, FREQUENCIES)
    )


def weekday_cluster_calendar(
    *,
    first_weekday: int,
    days_in_window: int,
    frequency: int = 6,
    start_hour: int = 15,
    duration_hours: int = 4,
    notice_minutes: int = 30,
) -> tuple[EventTime, ...]:
    """Schedule clusters of consecutive weekdays; weekday 0 is Monday, 6 is Sunday.

    For six events, uses two clusters of three consecutive weekdays. The
    second cluster begins at least one week after the first when possible.
    """
    if first_weekday not in range(7) or days_in_window <= 0 or frequency <= 0:
        raise ValueError("Invalid weekday, window or frequency")
    if not 0 <= start_hour < 24 or duration_hours <= 0 or notice_minutes < 0:
        raise ValueError("Invalid event timing")
    if frequency == 6:
        cluster_sizes = (3, 3)
    elif frequency == 10:
        cluster_sizes = (5, 5)
    else:
        cluster_sizes = (frequency,)
    weekdays = [d for d in range(days_in_window) if (first_weekday + d) % 7 < 5]
    if len(weekdays) < frequency:
        raise ValueError("Not enough weekdays")

    def runs(length: int, minimum_day: int) -> list[tuple[int, ...]]:
        return [
            tuple(range(day, day + length))
            for day in weekdays
            if day >= minimum_day and all((day + i) in weekdays for i in range(length))
        ]

    first_options = runs(cluster_sizes[0], 0)
    if not first_options:
        raise ValueError("No valid first cluster")
    selected = list(first_options[0])
    if len(cluster_sizes) == 2:
        second_options = runs(cluster_sizes[1], selected[-1] + 7)
        if not second_options:
            raise ValueError("No valid second cluster")
        selected.extend(second_options[0])
    elif frequency != len(selected):
        raise ValueError("Frequency requires more than one cluster")
    result = []
    for index, day in enumerate(selected, 1):
        start = day * DAY_MS + start_hour * HOUR_MS
        notice = start - notice_minutes * MINUTE_MS
        end = start + duration_hours * HOUR_MS
        if notice < 0 or end >= days_in_window * DAY_MS:
            raise ValueError("Event outside horizon")
        if result and notice < result[-1].end_ms:
            raise ValueError("Notice-to-end intervals overlap")
        result.append(EventTime(index, notice, start, end))
    return tuple(result)


def target_from_reference(
    reference_power_w: int,
    depth_permille: int,
) -> int:
    """Calculate a curtailment target from baseline power."""

    if reference_power_w < 0:
        raise ValueError("Reference power cannot be negative")

    if not 0 <= depth_permille <= 1000:
        raise ValueError("Depth must be between 0 and 1000 permille")

    return (reference_power_w * (1000 - depth_permille)) // 1000


class PowerTransition(Protocol):
    """Fields required to extract reference power."""

    @property
    def time_ms(self) -> int: ...

    @property
    def record_id(self) -> int: ...

    @property
    def power_after_w(self) -> int: ...


def reference_power_at(
    transitions: Iterable[PowerTransition],
    start_ms: int,
    initial_power_w: int,
) -> int:
    """Return reference power immediately before an event starts.

    Uses the last transition strictly before start_ms.
    If none exists, returns the initial power draw.
    """
    if start_ms < 0:
        raise ValueError("Event start must be nonnegative")

    if initial_power_w < 0:
        raise ValueError("Initial power cannot be negative")

    latest_key = None
    reference_power = initial_power_w

    for transition in transitions:
        if transition.time_ms >= start_ms:
            continue

        key = (transition.time_ms, transition.record_id)

        if latest_key is None or key > latest_key:
            latest_key = key
            reference_power = transition.power_after_w

    return reference_power


@dataclass(frozen=True, slots=True)
class CalibratedEvent:
    seed: int
    event_id: int
    notice_ms: int
    start_ms: int
    end_ms: int
    reference_power_w: int
    target_w: int
    reference_run_id: str


def calibrate_targets(
    calendar: tuple[EventTime, ...],
    seeds: range,
    reference_runner: Callable,
    depth_permille: int = 250,
) -> tuple[CalibratedEvent, ...]:
    """Calibrate event targets using zero-event reference runs.

    reference_runner(seed) returns:
        (transitions, initial_power_w, reference_run_id)
    """
    if not 0 <= depth_permille <= 1000:
        raise ValueError("Invalid curtailment depth")

    results = []

    for seed in seeds:
        transitions, initial_power_w, run_id = reference_runner(seed)

        for event in calendar:
            reference_power = reference_power_at(
                transitions,
                event.start_ms,
                initial_power_w,
            )

            results.append(
                CalibratedEvent(
                    seed=seed,
                    event_id=event.event_id,
                    notice_ms=event.notice_ms,
                    start_ms=event.start_ms,
                    end_ms=event.end_ms,
                    reference_power_w=reference_power,
                    target_w=target_from_reference(
                        reference_power,
                        depth_permille,
                    ),
                    reference_run_id=run_id,
                )
            )

    return tuple(results)


def write_calibrated_events_csv(
    events: Iterable[CalibratedEvent],
    output_path: str | Path,
) -> None:
    """Write calibrated curtailment events to CSV."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "seed",
        "event_id",
        "notice_ms",
        "start_ms",
        "end_ms",
        "P_ref",
        "target_w",
        "reference_run_id",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()

        for event in events:
            writer.writerow(
                {
                    "seed": event.seed,
                    "event_id": event.event_id,
                    "notice_ms": event.notice_ms,
                    "start_ms": event.start_ms,
                    "end_ms": event.end_ms,
                    "P_ref": event.reference_power_w,
                    "target_w": event.target_w,
                    "reference_run_id": event.reference_run_id,
                }
            )
