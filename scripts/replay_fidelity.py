"""Compare a zero-event replay's queue times with the recorded Helios trace, per tenant.

For every new job of the slice (carry-over jobs excluded) that started in the replay, this
compares the simulated queue time (first start minus submission) with the recorded one
(start_time minus submit_time) and reports, per tenant and pooled: the share of jobs whose
simulated start equals the recorded start, the two-sample KS distance, the Wasserstein-1
distance in seconds, and the p50, p90 and p99 queue-time errors in seconds. The window
start is the slice's own: every new job's recorded submission less its ``submit_ms``.
"""

import argparse
import csv
import zipfile
from bisect import bisect_right
from datetime import datetime, timedelta
from pathlib import Path

TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def ks_distance(left: list[float], right: list[float]) -> float:
    """Largest gap between the two empirical CDFs."""
    a, b = sorted(left), sorted(right)
    points = sorted(set(a) | set(b))
    return max(abs(bisect_right(a, x) / len(a) - bisect_right(b, x) / len(b)) for x in points)


def wasserstein(left: list[float], right: list[float]) -> float:
    """Wasserstein-1 distance between two equal-size empirical samples."""
    return sum(abs(x - y) for x, y in zip(sorted(left), sorted(right), strict=True)) / len(left)


def summarize(rows: list[tuple[float, float, bool]]) -> dict[str, float]:
    recorded = [row[0] for row in rows]
    simulated = [row[1] for row in rows]
    summary = {
        "jobs": float(len(rows)),
        "exact_start_share": sum(row[2] for row in rows) / len(rows),
        "ks": ks_distance(recorded, simulated),
        "wasserstein_s": wasserstein(recorded, simulated),
    }
    for name, fraction in (("p50", 0.5), ("p90", 0.9), ("p99", 0.99)):
        summary[f"{name}_error_s"] = _percentile(simulated, fraction) - _percentile(
            recorded, fraction
        )
    return summary


def window_start(jobs: dict[str, dict[str, str]], recorded: dict[str, dict[str, str]]) -> datetime:
    """The slice's window start, which every new job's recorded submission must agree on."""
    starts = {
        datetime.strptime(recorded[job_id]["submit_time"], TIME_FORMAT)
        - timedelta(milliseconds=int(job["submit_ms"]))
        for job_id, job in jobs.items()
    }
    if len(starts) != 1:
        raise ValueError("The slice's new jobs do not share one window start")
    return starts.pop()


def compare(
    slice_path: Path, archive_path: Path, run: Path
) -> tuple[int, dict[str, list[tuple[float, float, bool]]]]:
    """Unstarted new jobs, and each tenant's (recorded, simulated, exact start) per new job."""
    with slice_path.open(newline="", encoding="utf-8") as stream:
        jobs = {
            row["job_id"]: row for row in csv.DictReader(stream) if row["carry_over"] == "false"
        }
    with (
        zipfile.ZipFile(archive_path) as archive,
        archive.open("data/Venus/cluster_log.csv") as stream,
    ):
        recorded = {
            row["job_id"]: row
            for row in csv.DictReader(line.decode("utf-8-sig") for line in stream)
            if row["job_id"] in jobs
        }
    with (run / "observations.csv").open(newline="", encoding="utf-8") as stream:
        simulated = {row["job_id"]: row for row in csv.DictReader(stream) if row["job_id"] in jobs}
    origin = window_start(jobs, recorded)

    by_tenant: dict[str, list[tuple[float, float, bool]]] = {}
    unstarted = 0
    for job_id, job in jobs.items():
        start = simulated[job_id]["first_start_ms"].strip()
        if not start:
            unstarted += 1
            continue
        submitted = datetime.strptime(recorded[job_id]["submit_time"], TIME_FORMAT)
        started = datetime.strptime(recorded[job_id]["start_time"], TIME_FORMAT)
        recorded_queue = (started - submitted).total_seconds()
        simulated_queue = (int(start) - int(job["submit_ms"])) / 1000
        exact = int(start) == round((started - origin).total_seconds() * 1000)
        by_tenant.setdefault(job["tenant"], []).append((recorded_queue, simulated_queue, exact))
    return unstarted, by_tenant


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Exported zero-event run folder")
    parser.add_argument("--slice", type=Path, default=Path("data/interim/venus_top5_20200921.csv"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/helios/data.zip"))
    args = parser.parse_args()
    unstarted, by_tenant = compare(args.slice, args.archive, args.run)
    jobs = sum(len(rows) for rows in by_tenant.values()) + unstarted

    columns = (
        "jobs",
        "exact_start_share",
        "ks",
        "wasserstein_s",
        "p50_error_s",
        "p90_error_s",
        "p99_error_s",
    )
    print(f"New jobs: {jobs}; started in the replay: {jobs - unstarted}")
    print("| tenant | " + " | ".join(columns) + " |")
    print("|---" * (len(columns) + 1) + "|")
    groups = sorted(by_tenant.items(), key=lambda item: item[0].encode("utf-8"))
    groups.append(("all", [row for rows in by_tenant.values() for row in rows]))
    for tenant, rows in groups:
        summary = summarize(rows)
        cells = [f"{summary[c]:.0f}" if c == "jobs" else f"{summary[c]:.3f}" for c in columns]
        print(f"| {tenant} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
