"""The dispatcher's runtime estimates, separate from the predictions curtailment policies see.

A backfilling dispatcher needs each job's expected runtime. Three rules are available:

- ``user-history``: the mean recorded duration of the user's last two GPU jobs that ended
  before this job's submission (Tsafrir, Etsion and Feitelson, IEEE TPDS 2007), or the time
  limit when the user has no such job. Only jobs that ended strictly before the submission
  count, over the whole recorded trace, including jobs before the replay window and jobs
  of every virtual cluster.
- ``recorded``: the job's own recorded duration, an oracle bound.
- ``limit``: the 14-day time limit Venus jobs ran under, a pessimistic bound.

Every estimate is capped at the limit. A job already running at the window start replays
only its remaining time, so its estimate is reduced by the time it had already run, with a
floor of 1 ms.

The materializer writes what the rules need beyond the slice, each job's elapsed time and
user-history estimate, to a history file beside the slice, so the slice CSV and its hash are
unchanged.
"""

import csv
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fairdr.config import SchedulerEstimate

LIMIT_MS = 1_209_600_000
"""The 14-day time limit: Venus TIMEOUT jobs end a few seconds after it."""

HISTORY_COLUMNS = ("job_id", "elapsed_ms", "user_history_ms")


@dataclass(frozen=True, slots=True)
class JobHistory:
    """What a job's estimate needs beyond its slice row.

    ``elapsed_ms`` is the time a job running at the window start had already run, 0 for
    every other job; ``user_history_ms`` is the user-history mean, ``None`` without history.
    """

    elapsed_ms: int
    user_history_ms: int | None


class UserHistory:
    """Every user's finished GPU jobs, ordered by end time and then job ID.

    The order is total, so the result never depends on the order of the input rows.
    """

    def __init__(self, finished: Iterable[tuple[str, datetime, int, int]]) -> None:
        """``finished`` holds (user, end time, job ID, recorded duration in ms) per job."""
        by_user: dict[str, list[tuple[datetime, int, int]]] = {}
        for user, end, job_id, duration_ms in finished:
            if duration_ms <= 0:
                raise ValueError(f"Job {job_id} has a nonpositive duration")
            by_user.setdefault(user, []).append((end, job_id, duration_ms))
        self._ends: dict[str, list[datetime]] = {}
        self._durations: dict[str, list[int]] = {}
        for user, jobs in by_user.items():
            jobs.sort(key=lambda job: (job[0], job[1]))
            self._ends[user] = [end for end, _, _ in jobs]
            self._durations[user] = [duration for _, _, duration in jobs]

    def estimate_ms(self, user: str, submitted: datetime) -> int | None:
        """The mean duration of the user's last two jobs that ended before ``submitted``.

        One such job gives its own duration; none gives ``None``. Durations are whole
        milliseconds and the mean rounds down.
        """
        ends = self._ends.get(user)
        if not ends:
            return None
        count = bisect_left(ends, submitted)
        recent = self._durations[user][max(0, count - 2) : count]
        return sum(recent) // len(recent) if recent else None


def scheduler_estimate_ms(
    rule: SchedulerEstimate, *, service_ms: int, elapsed_ms: int, user_history_ms: int | None
) -> int:
    """The estimate a job carries into the dispatcher, from its arrival in the replay.

    ``service_ms`` is the slice's service time, the remaining time for a job running at the
    window start; ``elapsed_ms`` is the time such a job had already run.
    """
    if service_ms <= 0 or elapsed_ms < 0:
        raise ValueError("Service must be positive and elapsed time nonnegative")
    if user_history_ms is not None and user_history_ms <= 0:
        raise ValueError("A user-history estimate must be positive")
    match rule:
        case "recorded":
            whole = service_ms + elapsed_ms
        case "limit":
            whole = LIMIT_MS
        case "user-history":
            whole = LIMIT_MS if user_history_ms is None else user_history_ms
        case _:
            raise ValueError(f"Unknown scheduler estimate rule {rule!r}")
    return max(1, min(whole, LIMIT_MS) - elapsed_ms)


def history_path(slice_path: Path) -> Path:
    """The history file the materializer writes beside a slice."""
    return Path(slice_path).with_suffix(".scheduler.csv")


def write_history(path: Path, rows: Mapping[int, JobHistory]) -> None:
    """Write UTF-8/LF rows in job ID order; an empty cell means no user history."""
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HISTORY_COLUMNS)
        for job_id in sorted(rows):
            row = rows[job_id]
            history = "" if row.user_history_ms is None else row.user_history_ms
            writer.writerow((job_id, row.elapsed_ms, history))


def read_history(path: Path) -> dict[int, JobHistory]:
    """Read and validate a history file."""
    result: dict[int, JobHistory] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or tuple(reader.fieldnames) != HISTORY_COLUMNS:
            raise ValueError(f"History file must have the columns {', '.join(HISTORY_COLUMNS)}")
        for row_number, row in enumerate(reader, start=2):
            try:
                job_id = int(row["job_id"])
                elapsed_ms = int(row["elapsed_ms"])
                cell = row["user_history_ms"].strip()
                user_history_ms = int(cell) if cell else None
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid history row {row_number}") from error
            if job_id in result:
                raise ValueError(f"Duplicate job ID {job_id} in the history file")
            if elapsed_ms < 0 or (user_history_ms is not None and user_history_ms <= 0):
                raise ValueError(f"Invalid history row {row_number}")
            result[job_id] = JobHistory(elapsed_ms, user_history_ms)
    return result
