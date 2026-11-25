"""Replay fidelity of zero-event runs against the recorded Venus trace, per tenant and pooled.

For each exported run it compares every new job's simulated queue time (first start minus
submission) and completion time (finish minus submission) with the recorded ones, on two
submission windows: the whole slice window and 11 to 22 September (days 10 to 22 of a
1 September slice). Per tenant and pooled it reports the KS distance, the Wasserstein-1
distance, the p50, p90 and p99 queue-time errors (simulated quantile minus recorded), the
share of jobs that waited zero seconds in each, the mean JCT error, and the tenant's busy
GPUs as a share of its quota, simulated against recorded for the same jobs, with the mean
absolute hourly difference. With ``--against`` the reference is another run instead of the
trace, which measures the noise floor of input shaking.

The window start is the slice's own: every new job's recorded submission less its
``submit_ms``.
"""

import argparse
import csv
import io
import json
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import numpy.typing as npt

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
DAY_MS = 86_400_000
HOUR_MS = 3_600_000
WINDOWS = {"full": (0, 26), "11-22": (10, 22)}
"""Submission windows in days from the slice's window start."""

type Floats = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Job:
    tenant: str
    gpus: int
    submit_ms: int
    carry_over: bool


@dataclass(frozen=True, slots=True)
class Span:
    """A job's queue start and end in ms from the window start (submission, start, finish)."""

    submit_ms: int
    start_ms: int
    finish_ms: int


def load_slice(path: Path) -> dict[int, Job]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {
            int(row["job_id"]): Job(
                row["tenant"], int(row["gpus"]), int(row["submit_ms"]), row["carry_over"] == "true"
            )
            for row in csv.DictReader(stream)
        }


def recorded_spans(archive: Path, jobs: dict[int, Job]) -> dict[int, Span]:
    """Recorded submission, start and end of every slice job, from the slice's window start."""
    times: dict[int, tuple[datetime, datetime, datetime]] = {}
    with zipfile.ZipFile(archive) as stream, stream.open("data/Venus/cluster_log.csv") as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig")):
            job_id = int(row["job_id"])
            if job_id in jobs:
                times[job_id] = (
                    datetime.strptime(row["submit_time"], TIME_FORMAT),
                    datetime.strptime(row["start_time"], TIME_FORMAT),
                    datetime.strptime(row["end_time"], TIME_FORMAT),
                )
    missing = set(jobs) - set(times)
    if missing:
        raise ValueError(f"Slice jobs missing from the trace: {sorted(missing)[:5]}")
    origins = {
        times[job_id][0] - timedelta(milliseconds=job.submit_ms)
        for job_id, job in jobs.items()
        if not job.carry_over
    }
    if len(origins) != 1:
        raise ValueError("The slice's new jobs do not share one window start")
    origin = origins.pop()

    def ms(moment: datetime) -> int:
        return round((moment - origin).total_seconds() * 1000)

    return {
        job_id: Span(jobs[job_id].submit_ms, ms(start), ms(end))
        for job_id, (_, start, end) in times.items()
    }


def run_spans(run: Path, jobs: dict[int, Job]) -> tuple[dict[int, Span], dict[str, int]]:
    """A run's start and finish per job, and its tenants' quotas from the manifest."""
    with (run / "observations.csv").open(encoding="utf-8", newline="") as stream:
        spans = {}
        for row in csv.DictReader(stream):
            job_id = int(row["job_id"])
            if not row["first_start_ms"].strip() or not row["finish_ms"].strip():
                raise ValueError(f"Job {job_id} did not finish within the run's horizon")
            spans[job_id] = Span(
                jobs[job_id].submit_ms, int(row["first_start_ms"]), int(row["finish_ms"])
            )
    if set(spans) != set(jobs):
        raise ValueError("The run's jobs differ from the slice's")
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    tenants = manifest["configuration"]["topology"]["tenants"]
    return spans, {tenant["tenant"]: tenant["quota_gpus"] for tenant in tenants}


def ks_distance(left: Floats, right: Floats) -> float:
    """Largest gap between the two empirical CDFs."""
    a, b = np.sort(left), np.sort(right)
    points = np.union1d(a, b)
    gap = np.searchsorted(a, points, side="right") / len(a) - np.searchsorted(
        b, points, side="right"
    ) / len(b)
    return float(np.max(np.abs(gap)))


def busy_by_hour(intervals: Sequence[tuple[int, int, int]], first_ms: int, end_ms: int) -> Floats:
    """Mean busy GPUs in each hour of [first_ms, end_ms) from (start, finish, GPUs) triples."""
    hours = (end_ms - first_ms) // HOUR_MS
    busy = np.zeros(hours + 1)
    full = np.zeros(hours + 1)
    for start, finish, gpus in intervals:
        begin, stop = max(start, first_ms) - first_ms, min(finish, end_ms) - first_ms
        if stop <= begin:
            continue
        head, tail = begin // HOUR_MS, (stop - 1) // HOUR_MS
        if head == tail:
            busy[head] += gpus * (stop - begin) / HOUR_MS
            continue
        busy[head] += gpus * ((head + 1) * HOUR_MS - begin) / HOUR_MS
        busy[tail] += gpus * (stop - tail * HOUR_MS) / HOUR_MS
        full[head + 1] += gpus
        full[tail] -= gpus
    return (busy + np.cumsum(full))[:hours]


def summarize(
    reference: Sequence[Span],
    simulated: Sequence[Span],
    ref_busy: Floats,
    sim_busy: Floats,
    capacity: int,
) -> dict[str, float]:
    ref_queue = np.array([(s.start_ms - s.submit_ms) / 1000 for s in reference])
    sim_queue = np.array([(s.start_ms - s.submit_ms) / 1000 for s in simulated])
    ref_jct = np.array([(s.finish_ms - s.submit_ms) / 1000 for s in reference])
    sim_jct = np.array([(s.finish_ms - s.submit_ms) / 1000 for s in simulated])
    row = {
        "jobs": float(len(ref_queue)),
        "ks": ks_distance(ref_queue, sim_queue),
        "wasserstein_s": float(np.mean(np.abs(np.sort(sim_queue) - np.sort(ref_queue)))),
    }
    for name, fraction in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99)):
        row[f"{name}_error_s"] = float(
            np.quantile(sim_queue, fraction) - np.quantile(ref_queue, fraction)
        )
    return row | {
        "zero_wait_reference": float(np.mean(ref_queue == 0)),
        "zero_wait_simulated": float(np.mean(sim_queue == 0)),
        "mean_queue_reference_s": float(ref_queue.mean()),
        "mean_queue_simulated_s": float(sim_queue.mean()),
        "mean_jct_error": float(sim_jct.mean() / ref_jct.mean() - 1),
        "utilization_reference": float(ref_busy.mean() / capacity),
        "utilization_simulated": float(sim_busy.mean() / capacity),
        "utilization_hourly_mae": float(np.mean(np.abs(sim_busy - ref_busy)) / capacity),
    }


def report(
    jobs: dict[int, Job],
    reference: dict[int, Span],
    simulated: dict[int, Span],
    quotas: dict[str, int],
) -> list[dict[str, str | float]]:
    """Rows per window and tenant, then pooled ("all"), in UTF-8 tenant order."""
    rows: list[dict[str, str | float]] = []
    tenants = sorted({job.tenant for job in jobs.values()}, key=lambda name: name.encode())
    for window, (first_day, end_day) in WINDOWS.items():
        first_ms, end_ms = first_day * DAY_MS, end_day * DAY_MS
        busy: dict[str, tuple[Floats, Floats]] = {}
        chosen: dict[str, list[int]] = {}
        for tenant in tenants:
            members = [job_id for job_id, job in jobs.items() if job.tenant == tenant]
            ref = [(reference[j].start_ms, reference[j].finish_ms, jobs[j].gpus) for j in members]
            sim = [(simulated[j].start_ms, simulated[j].finish_ms, jobs[j].gpus) for j in members]
            busy[tenant] = (
                busy_by_hour(ref, first_ms, end_ms),
                busy_by_hour(sim, first_ms, end_ms),
            )
            chosen[tenant] = [
                job_id
                for job_id in members
                if not jobs[job_id].carry_over and first_ms <= jobs[job_id].submit_ms < end_ms
            ]
        groups = [(tenant, [tenant]) for tenant in tenants if chosen[tenant]]
        groups.append(("all", tenants))
        for label, names in groups:
            ids = [job_id for name in names for job_id in chosen[name]]
            if not ids:
                continue
            summary = summarize(
                [reference[j] for j in ids],
                [simulated[j] for j in ids],
                np.sum([busy[name][0] for name in names], axis=0),
                np.sum([busy[name][1] for name in names], axis=0),
                sum(quotas[name] for name in names),
            )
            rows.append({"window": window, "tenant": label} | summary)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Exported zero-event run folder")
    parser.add_argument("--slice", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/helios/data.zip"))
    parser.add_argument("--against", type=Path, help="Compare with this run, not the trace")
    parser.add_argument("--output", type=Path, help="Write every row to this CSV")
    args = parser.parse_args()
    jobs = load_slice(args.slice)
    simulated, quotas = run_spans(args.run, jobs)
    if args.against is None:
        reference = recorded_spans(args.archive, jobs)
    else:
        reference, _ = run_spans(args.against, jobs)
    rows = report(jobs, reference, simulated, quotas)
    if args.output is not None:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    columns = [name for name in rows[0] if name not in ("window", "tenant")]
    for window in WINDOWS:
        print(f"\nSubmissions {window}")
        print("| tenant | " + " | ".join(columns) + " |")
        print("|---" * (len(columns) + 1) + "|")
        for row in rows:
            if row["window"] == window:
                cells = [f"{row[c]:.0f}" if c == "jobs" else f"{row[c]:.3f}" for c in columns]
                print(f"| {row['tenant']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
