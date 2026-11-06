"""D24 event-calendar schedules and factorial sweep dimensions."""

from dataclasses import dataclass
from itertools import product

from fairdr.workload.events import DAY_MS, HOUR_MS, MINUTE_MS, EventTime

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
    """Schedule consecutive weekday clusters; weekday 0=Monday, 6=Sunday.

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
