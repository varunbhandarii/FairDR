"""Deterministic curtailment event calendars, sweep grids and reference calibration."""

import csv
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, timedelta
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


@dataclass(frozen=True, slots=True)
class CalendarSweep:
    """One cell of the calendar grid; depth sets the target, the rest set the times."""

    depth_percent: int
    duration_hours: int
    notice_minutes: int
    frequency: int


def sweep_grid() -> tuple[CalendarSweep, ...]:
    """Every depth, duration, notice and frequency combination (400 cells)."""
    return tuple(
        CalendarSweep(*values)
        for values in product(DEPTH_PERCENT, DURATION_HOURS, NOTICE_MINUTES, FREQUENCIES)
    )


@dataclass(frozen=True, slots=True)
class CalendarSpec:
    """Two clusters of consecutive weekdays holding half of the events each.

    Defaults are the full-window anchor: six events on 8 to 10 and 15 to 17 September 2020,
    15:00 to 19:00 trace-local with 30 minutes' notice. Event days must fall in
    ``[first_day, end_before)``; before 8 September the recorded concurrency differs.
    """

    frequency: int = 6
    duration_hours: int = 4
    notice_minutes: int = 30
    start_hour: int = 15
    cluster_starts: tuple[date, date] = (date(2020, 9, 8), date(2020, 9, 15))
    first_day: date = date(2020, 9, 8)
    end_before: date = date(2020, 9, 23)


def event_days(spec: CalendarSpec) -> tuple[date, ...]:
    """Each cluster takes ``frequency / 2`` weekdays in a row from its start, skipping weekends.

    Frequencies nest: every event day of frequency k is also an event day of any larger one.
    """
    if (
        type(spec.frequency) is not int
        or spec.frequency <= 0
        or spec.frequency % 2
        or len(spec.cluster_starts) != 2
    ):
        raise ValueError("Use a positive even frequency split over two clusters")
    days: list[date] = []
    for start in spec.cluster_starts:
        if start.weekday() >= 5:
            raise ValueError(f"Cluster start {start} is not a weekday")
        cluster: list[date] = []
        day = start
        while len(cluster) < spec.frequency // 2:
            if day.weekday() < 5:
                cluster.append(day)
            day += timedelta(days=1)
        days.extend(cluster)
    if len(set(days)) != len(days):
        raise ValueError("Calendar clusters overlap")
    if any(not spec.first_day <= day < spec.end_before for day in days):
        raise ValueError(f"Event days must fall from {spec.first_day} to before {spec.end_before}")
    return tuple(sorted(days))


def cluster_calendar(
    spec: CalendarSpec, window_start: date, horizon_ms: int
) -> tuple[EventTime, ...]:
    """Event times in integer milliseconds from the window start, trace-local midnight.

    Weekdays come from the dates themselves. Every event must end before ``horizon_ms``,
    the run horizon, and notice-to-end intervals must not overlap.
    """
    for name in ("duration_hours", "notice_minutes", "start_hour"):
        if type(getattr(spec, name)) is not int:
            raise ValueError(f"{name} must be an integer")
    if not 0 <= spec.start_hour < 24 or spec.duration_hours <= 0 or spec.notice_minutes < 0:
        raise ValueError("Invalid event timing")
    if type(horizon_ms) is not int or horizon_ms <= 0:
        raise ValueError("horizon_ms must be a positive integer")
    events: list[EventTime] = []
    for event_id, day in enumerate(event_days(spec), start=1):
        start_ms = (day - window_start).days * DAY_MS + spec.start_hour * HOUR_MS
        notice_ms = start_ms - spec.notice_minutes * MINUTE_MS
        end_ms = start_ms + spec.duration_hours * HOUR_MS
        if notice_ms < 0:
            raise ValueError(f"Event on {day} gives notice before the window starts")
        if end_ms >= horizon_ms:
            raise ValueError(f"Event on {day} does not end before the run horizon")
        if events and notice_ms < events[-1].end_ms:
            raise ValueError("Event notice-to-end intervals must not overlap")
        events.append(EventTime(event_id, notice_ms, start_ms, end_ms))
    return tuple(events)


def target_from_reference(
    reference_power_w: int,
    depth_permille: int,
) -> int:
    """Calculate a curtailment target from baseline power."""

    if not 0 <= depth_permille <= 1000:
        raise ValueError("Depth must be between 0 and 1000 permille")

    return target_from_basis_points(reference_power_w, 10 * depth_permille)


def target_from_basis_points(reference_power_w: int, depth_basis_points: int) -> int:
    """The target for a depth in basis points (hundredths of a percent), in exact integers.

    ``floor(P_ref * (10000 - depth) / 10000)``: the permille rule at a finer step, so a
    depth of ``10 * d`` basis points gives exactly the target of ``d`` permille.
    """
    if reference_power_w < 0:
        raise ValueError("Reference power cannot be negative")

    if not 0 <= depth_basis_points <= 10_000:
        raise ValueError("Depth must be between 0 and 10000 basis points")

    return (reference_power_w * (10_000 - depth_basis_points)) // 10_000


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
    depth_permille: int | None = None,
    *,
    depth_basis_points: int | None = None,
) -> tuple[CalibratedEvent, ...]:
    """Calibrate event targets using zero-event reference runs.

    reference_runner(seed) returns:
        (transitions, initial_power_w, reference_run_id)

    The depth is given in permille or in basis points, not both; the default is 250
    permille.
    """
    if depth_basis_points is None:
        permille = 250 if depth_permille is None else depth_permille
        if not 0 <= permille <= 1000:
            raise ValueError("Invalid curtailment depth")
        depth_basis_points = 10 * permille
    elif depth_permille is not None:
        raise ValueError("Give the depth in permille or in basis points, not both")
    if not 0 <= depth_basis_points <= 10_000:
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
                    target_w=target_from_basis_points(
                        reference_power,
                        depth_basis_points,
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
