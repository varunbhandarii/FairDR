"""Deterministic daily curtailment event calendar."""

import csv
from collections.abc import Callable, Iterable
from dataclasses import dataclass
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
