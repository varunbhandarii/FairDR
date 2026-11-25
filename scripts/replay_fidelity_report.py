"""Replay fidelity of a zero-event run against the recorded Venus trace, per tenant and pooled.

For every new job of the run's slice (carry-over jobs excluded) it compares the simulated
queue time (first start minus submission) and completion time (finish minus submission)
with the recorded ones, on two submission windows: the whole slice window and 11 to 22
September (days 10 to 22 of a 1 September slice). The leading columns, per tenant and pooled,
are the Wasserstein-1 distance of queue times and the share of jobs that waited zero seconds
in the replay and in the trace. Then come the p50, p90 and p99 queue-time errors (simulated
quantile minus recorded), the mean queue times, the mean JCT error, the share of jobs whose
simulated start equals the recorded start, and the KS distance, both as measured and with
waits under 60 s counted as zero. Last come the tenant's busy GPUs as a share of its quota,
simulated against recorded for the same jobs, and their mean absolute hourly difference.

With ``--against`` the reference is another run instead of the trace, which measures the
noise floor of input shaking. Jobs a run never started are left out of every comparison;
jobs it started but did not finish are left out of the JCT comparison and count as busy until
the run's horizon. The slice defaults to the run's configured workload, and the window start
is the slice's own: every new job's recorded submission less its ``submit_ms``.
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
ZERO_THRESHOLD_S = 60
"""Waits under this count as zero in the KS sensitivity: dispatch latency, not queueing."""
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
    """A job's submission, first start and finish in ms from the window start.

    A run leaves the start or the finish ``None`` when it did not reach it by its horizon.
    """

    submit_ms: int
    start_ms: int | None
    finish_ms: int | None


@dataclass(frozen=True, slots=True)
class Run:
    spans: dict[int, Span]
    quotas: dict[str, int]
    horizon_ms: int
    workload_path: str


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


def load_run(run: Path) -> Run:
    """A run's observed spans by job ID and the settings of its manifest that matter here."""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    configuration = manifest["configuration"]
    tenants = configuration["topology"]["tenants"]
    with (run / "observations.csv").open(encoding="utf-8", newline="") as stream:
        observed = {int(row["job_id"]): row for row in csv.DictReader(stream)}

    def optional(cell: str) -> int | None:
        return int(cell) if cell.strip() else None

    spans = {
        job_id: Span(-1, optional(row["first_start_ms"]), optional(row["finish_ms"]))
        for job_id, row in observed.items()
    }
    return Run(
        spans,
        {tenant["tenant"]: tenant["quota_gpus"] for tenant in tenants},
        configuration["horizon_ms"],
        configuration["workload_path"],
    )


def run_spans(run: Run, jobs: dict[int, Job]) -> dict[int, Span]:
    """The run's spans with each job's submission from the slice."""
    if set(run.spans) != set(jobs):
        raise ValueError("The run's jobs differ from the slice's")
    return {
        job_id: Span(jobs[job_id].submit_ms, span.start_ms, span.finish_ms)
        for job_id, span in run.spans.items()
    }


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


def _waits(spans: Sequence[Span]) -> Floats:
    return np.array([(s.start_ms - s.submit_ms) / 1000 for s in spans if s.start_ms is not None])


def summarize(
    reference: Sequence[Span],
    simulated: Sequence[Span],
    ref_busy: Floats,
    sim_busy: Floats,
    capacity: int,
) -> dict[str, float]:
    """Metrics over paired jobs that both runs started; JCT over jobs both finished."""
    ref_queue, sim_queue = _waits(reference), _waits(simulated)
    jct: list[tuple[float, float]] = []
    for ref, sim in zip(reference, simulated, strict=True):
        if ref.finish_ms is not None and sim.finish_ms is not None:
            jct.append(
                ((ref.finish_ms - ref.submit_ms) / 1000, (sim.finish_ms - sim.submit_ms) / 1000)
            )
    ref_jct, sim_jct = np.array([r for r, _ in jct]), np.array([s for _, s in jct])
    row = {
        "jobs": float(len(ref_queue)),
        "wasserstein_s": float(np.mean(np.abs(np.sort(sim_queue) - np.sort(ref_queue)))),
        "zero_wait_simulated": float(np.mean(sim_queue == 0)),
        "zero_wait_reference": float(np.mean(ref_queue == 0)),
    }
    for name, fraction in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99)):
        row[f"{name}_error_s"] = float(
            np.quantile(sim_queue, fraction) - np.quantile(ref_queue, fraction)
        )
    short = ZERO_THRESHOLD_S
    return row | {
        "mean_queue_simulated_s": float(sim_queue.mean()),
        "mean_queue_reference_s": float(ref_queue.mean()),
        "mean_jct_error": float(sim_jct.mean() / ref_jct.mean() - 1) if jct else float("nan"),
        "exact_start_share": float(
            np.mean(
                [
                    ref.start_ms == sim.start_ms
                    for ref, sim in zip(reference, simulated, strict=True)
                ]
            )
        ),
        "ks": ks_distance(ref_queue, sim_queue),
        f"ks_zero_below_{short}s": ks_distance(
            np.where(ref_queue < short, 0, ref_queue), np.where(sim_queue < short, 0, sim_queue)
        ),
        "utilization_simulated": float(sim_busy.mean() / capacity),
        "utilization_reference": float(ref_busy.mean() / capacity),
        "utilization_hourly_mae": float(np.mean(np.abs(sim_busy - ref_busy)) / capacity),
    }


def report(
    jobs: dict[int, Job],
    reference: dict[int, Span],
    simulated: dict[int, Span],
    quotas: dict[str, int],
    horizon_ms: int,
) -> list[dict[str, str | float]]:
    """Rows per window and tenant, then pooled ("all"), in UTF-8 tenant order."""

    def busy(spans: dict[int, Span], members: list[int]) -> list[tuple[int, int, int]]:
        intervals = []
        for job_id in members:
            span = spans[job_id]
            if span.start_ms is not None:
                finish = horizon_ms if span.finish_ms is None else span.finish_ms
                intervals.append((span.start_ms, finish, jobs[job_id].gpus))
        return intervals

    rows: list[dict[str, str | float]] = []
    tenants = sorted({job.tenant for job in jobs.values()}, key=lambda name: name.encode())
    for window, (first_day, end_day) in WINDOWS.items():
        first_ms, end_ms = first_day * DAY_MS, end_day * DAY_MS
        hourly: dict[str, tuple[Floats, Floats]] = {}
        chosen: dict[str, list[int]] = {}
        for tenant in tenants:
            members = [job_id for job_id, job in jobs.items() if job.tenant == tenant]
            hourly[tenant] = (
                busy_by_hour(busy(reference, members), first_ms, end_ms),
                busy_by_hour(busy(simulated, members), first_ms, end_ms),
            )
            chosen[tenant] = [
                job_id
                for job_id in members
                if not jobs[job_id].carry_over
                and first_ms <= jobs[job_id].submit_ms < end_ms
                and reference[job_id].start_ms is not None
                and simulated[job_id].start_ms is not None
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
                np.sum([hourly[name][0] for name in names], axis=0),
                np.sum([hourly[name][1] for name in names], axis=0),
                sum(quotas[name] for name in names),
            )
            rows.append({"window": window, "tenant": label} | summary)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Exported zero-event run folder")
    parser.add_argument("--slice", type=Path, help="Default: the run's configured workload")
    parser.add_argument("--archive", type=Path, default=Path("data/raw/helios/data.zip"))
    parser.add_argument("--against", type=Path, help="Compare with this run, not the trace")
    parser.add_argument("--output", type=Path, help="Write every row to this CSV")
    args = parser.parse_args()
    run = load_run(args.run)
    jobs = load_slice(args.slice if args.slice is not None else Path(run.workload_path))
    simulated = run_spans(run, jobs)
    if args.against is None:
        reference = recorded_spans(args.archive, jobs)
    else:
        reference = run_spans(load_run(args.against), jobs)
    new = [job_id for job_id, job in jobs.items() if not job.carry_over]
    started = sum(simulated[job_id].start_ms is not None for job_id in new)
    finished = sum(simulated[job_id].finish_ms is not None for job_id in new)
    print(f"New jobs: {len(new)}; started in the replay: {started}; finished: {finished}")
    rows = report(jobs, reference, simulated, run.quotas, run.horizon_ms)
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
