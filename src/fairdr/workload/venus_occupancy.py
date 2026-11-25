"""Recorded GPU occupancy of Helios Venus tenants, for the in-domain feasibility ceiling.

Occupancy uses each job's recorded start and end times, so it is the schedule that actually
ran, not a replay. Hours are counted from a trace-local midnight, matching event calendars.
"""

import csv
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from fairdr.workload.helios import DROPS, MERGES, _time, _venus_csv

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Intervals:
    """Running intervals in hours from the window start, with their GPU counts."""

    start_h: FloatArray
    end_h: FloatArray
    gpus: FloatArray

    def __post_init__(self) -> None:
        n = self.start_h.shape
        if self.end_h.shape != n or self.gpus.shape != n:
            raise ValueError("Interval columns must align")
        if (self.end_h < self.start_h).any() or (self.gpus < 0).any():
            raise ValueError("Intervals end after they start and hold nonnegative GPUs")


def read_intervals(
    raw_dir: Path, tenants: frozenset[str], window_start: datetime, window_end: datetime
) -> Intervals:
    """Jobs of the named tenants (after the adapter's merges and drops) that overlap the
    window, from the Venus ``cluster_log.csv`` under ``raw_dir``."""
    if window_end <= window_start:
        raise ValueError("Empty window")
    starts: list[float] = []
    ends: list[float] = []
    gpus: list[float] = []
    with _venus_csv(Path(raw_dir)).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["vc"] in DROPS or MERGES.get(row["vc"], row["vc"]) not in tenants:
                continue
            try:
                count = int(float(row["gpu_num"]))
                start = _time(row["start_time"])
                finish = _time(row["end_time"])
            except (ValueError, TypeError, OverflowError):
                continue
            if count <= 0 or start is None or finish is None or finish <= start:
                continue
            if finish <= window_start or start >= window_end:
                continue
            starts.append((start - window_start).total_seconds() / 3600)
            ends.append((finish - window_start).total_seconds() / 3600)
            gpus.append(float(count))
    return Intervals(np.array(starts), np.array(ends), np.array(gpus))


def hourly_occupancy(intervals: Intervals, n_hours: int) -> FloatArray:
    """Mean GPUs in use in each hour ``[k, k + 1)`` for ``k < n_hours``, integrated exactly."""
    if n_hours <= 0:
        raise ValueError("n_hours must be positive")
    edges = np.arange(n_hours + 1, dtype=np.float64)
    start = np.clip(intervals.start_h, 0, n_hours)
    end = np.clip(intervals.end_h, 0, n_hours)

    def integral(times: FloatArray) -> FloatArray:
        # Integral over [0, edge] of the number of GPUs whose time has passed by then.
        order = np.argsort(times, kind="stable")
        sorted_times, sorted_gpus = times[order], intervals.gpus[order]
        passed = np.searchsorted(sorted_times, edges, side="left")
        weight = np.concatenate([[0.0], np.cumsum(sorted_gpus)])
        moment = np.concatenate([[0.0], np.cumsum(sorted_gpus * sorted_times)])
        return edges * weight[passed] - moment[passed]

    return np.clip(np.diff(integral(start) - integral(end)), 0.0, None)


def running_at(intervals: Intervals, instants: FloatArray) -> FloatArray:
    """GPUs running at each instant (``start <= instant < end``)."""
    start = np.sort(intervals.start_h)
    end = np.sort(intervals.end_h)
    started = np.concatenate([[0.0], np.cumsum(intervals.gpus[np.argsort(intervals.start_h)])])
    ended = np.concatenate([[0.0], np.cumsum(intervals.gpus[np.argsort(intervals.end_h)])])
    return (
        started[np.searchsorted(start, instants, side="right")]
        - ended[np.searchsorted(end, instants, side="right")]
    )


def cohort_persistence(intervals: Intervals, instants: FloatArray, hours: float) -> FloatArray:
    """Share of the GPUs running at each instant whose jobs are still running ``hours`` later;
    NaN when nothing runs."""
    if hours < 0:
        raise ValueError("hours must be nonnegative")
    running = running_at(intervals, instants)
    survivors = np.array(
        [
            intervals.gpus[(intervals.start_h <= t) & (intervals.end_h > t + hours)].sum()
            for t in np.asarray(instants, dtype=np.float64)
        ]
    )
    out = np.full(running.shape, np.nan)
    np.divide(survivors, running, out=out, where=running > 0)
    return out


@dataclass(frozen=True, slots=True)
class NodePower:
    """Absolute draws of our power sheet for an all-ON cluster without draining."""

    nodes: int
    gpus_per_node: int = 8
    host_w: float = 560.0
    bare_idle_w: float = 30.0
    active_w: float = 240.0

    @property
    def gpus(self) -> int:
        return self.nodes * self.gpus_per_node

    @property
    def floor_w(self) -> float:
        """Draw with every job paused and every node on."""
        return self.nodes * self.host_w + self.gpus * self.bare_idle_w


def cluster_power(occupancy: FloatArray, power: NodePower) -> tuple[FloatArray, FloatArray]:
    """IT power and removable power (all running jobs paused to bare idle) per hour; occupancy
    above the installed GPUs is clipped to them."""
    used = np.clip(occupancy, 0, power.gpus)
    removable = used * (power.active_w - power.bare_idle_w)
    return power.floor_w + removable, removable
