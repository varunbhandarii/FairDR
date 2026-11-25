"""Deterministic Helios Venus trace slicing with a warm start.

This module deliberately uses only the standard library. Input files remain local.
"""

import csv
import hashlib
import json
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from fairdr.workload.estimates import JobHistory, UserHistory, history_path, write_history

DROPS = frozenset({"vcEhP", "vcIya", "vcJLV", "vcJkd", "vcsBT"})
MERGES = {"vcbIW": "vcvGl", "vc6YE": "vcvGl", "vcOhe": "vcKeu", "vccJW": "vcKeu", "vcP2J": "vchA3"}
COLUMNS = (
    "job_id",
    "tenant",
    "user",
    "submit_ms",
    "service_ms",
    "gpus",
    "recorded_nodes",
    "carry_over",
    "state",
)


def _time(value: str) -> datetime | None:
    value = (value or "").strip()
    if not value or value.lower() in {"nan", "nat", "none"}:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _millis(later: datetime, earlier: datetime) -> int:
    return round((later - earlier).total_seconds() * 1000)


def _venus_csv(raw_dir: Path) -> Path:
    candidates = [p for p in raw_dir.rglob("cluster_log.csv") if p.parent.name.lower() == "venus"]
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one Venus cluster_log.csv under {raw_dir}; found {len(candidates)}"
        )
    return candidates[0]


def materialize_slice(
    raw_dir: Path,
    window_start: str,
    window_end: str,
    output_csv: Path,
    *,
    tenants: tuple[str, ...] | None = None,
    top_k: int | None = None,
) -> dict:
    """Write seed-free UTF-8/LF slice, history file and sidecar; return the sidecar metadata.

    ``top_k`` ranks tenants by GPU-hours of new jobs in the full September window,
    consistent with the recorded trace profile. Pass explicit tenants for reproducibility.
    The history file (``fairdr.workload.estimates``) holds what the dispatcher's runtime
    estimates need beyond the slice; its user histories draw on every valid GPU job of the
    trace, dropped virtual clusters included.
    """
    if (tenants is None) == (top_k is None):
        raise ValueError("Provide exactly one of tenants or top_k")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")
    begin, end = _time(window_start), _time(window_end)
    if begin is None or end is None or begin >= end:
        raise ValueError("Invalid window")
    source = _venus_csv(Path(raw_dir))
    audit = {"raw_rows": 0, "filtered_rows": 0, "dropped_vcs": 0}
    eligible = []
    finished: list[tuple[str, datetime, int, int]] = []
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            audit["raw_rows"] += 1
            try:
                gpus = int(float(row["gpu_num"]))
                duration = float(row["duration"])
                start = _time(row["start_time"])
                submit = _time(row["submit_time"])
                finish = _time(row["end_time"])
            except (ValueError, TypeError, OverflowError):
                continue
            if gpus <= 0 or duration <= 0 or start is None or submit is None or finish is None:
                continue
            finished.append(
                (row.get("user", ""), finish, int(row["job_id"]), round(duration * 1000))
            )
            if row["vc"] in DROPS:
                audit["dropped_vcs"] += 1
                continue
            audit["filtered_rows"] += 1
            eligible.append((row, MERGES.get(row["vc"], row["vc"]), gpus, start, submit, finish))
    if top_k is not None:
        # Top-k rule is based on the complete Sep 1–27 profiling window, not the sample.
        profile_begin, profile_end = datetime(2020, 9, 1), datetime(2020, 9, 27)
        totals: dict[str, float] = {}
        for row, tenant, gpus, _, submit, _ in eligible:
            if profile_begin <= submit < profile_end:
                totals[tenant] = totals.get(tenant, 0.0) + gpus * float(row["duration"])
        tenants = tuple(k for k, _ in sorted(totals.items(), key=lambda x: (-x[1], x[0]))[:top_k])
    assert tenants is not None
    selected = set(tenants)
    records = []
    history: dict[int, JobHistory] = {}
    users = UserHistory(finished)
    counts = {"new": 0, "running_carry": 0, "queued_carry": 0}
    for row, tenant, gpus, start, submit, finish in eligible:
        if tenant not in selected:
            continue
        carry = submit < begin and finish > begin
        new = begin <= submit < end
        if not (carry or new):
            continue
        service_ms = round(float(row["duration"]) * 1000)
        if carry:
            running = start < begin
            submit_ms = 0 if running else 1
            if running:
                # A job already running at the window start replays only its remaining time.
                service_ms = _millis(finish, begin)
            counts["running_carry" if running else "queued_carry"] += 1
        else:
            submit_ms = _millis(submit, begin)
            if submit_ms < 1000:
                raise ValueError(
                    "New job arrives before 1,000 ms, where only carry-over jobs may start"
                )
            counts["new"] += 1
        elapsed_ms = _millis(begin, start) if carry and start < begin else 0
        history[int(row["job_id"])] = JobHistory(
            elapsed_ms, users.estimate_ms(row.get("user", ""), submit)
        )
        records.append(
            {
                "job_id": row["job_id"],
                "tenant": tenant,
                "user": row.get("user", ""),
                "submit_ms": submit_ms,
                "service_ms": service_ms,
                "gpus": gpus,
                "recorded_nodes": int(float(row["node_num"])),
                "carry_over": str(carry).lower(),
                "state": row["state"],
            }
        )
    if len({r["job_id"] for r in records}) != len(records):
        raise ValueError("Duplicate job IDs in slice")
    records.sort(key=lambda r: (r["submit_ms"], int(r["job_id"])))
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    write_history(history_path(output_csv), history)
    archive = Path(raw_dir) / "data.zip"
    archive_sha256 = None
    if archive.is_file():
        with archive.open("rb") as stream:
            archive_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    metadata = {
        "archive_sha256": archive_sha256,
        "window_start": window_start,
        "window_end": window_end,
        "tenant_rule": "explicit" if top_k is None else f"top_{top_k}_gpu_hours_sep_1_to_27",
        "tenants": sorted(selected),
        "filter_audit": audit,
        "counts": counts,
        "row_count": len(records),
        "inputs_sha256": hashlib.sha256(output_csv.read_bytes()).hexdigest(),
        "history_sha256": hashlib.sha256(history_path(output_csv).read_bytes()).hexdigest(),
    }
    output_csv.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return metadata


def recorded_end_times(raw_dir: Path, job_ids: Iterable[int]) -> dict[int, datetime]:
    """Each given Venus job's recorded end time, in the trace's naive clock, in one pass."""
    wanted = {str(job_id) for job_id in job_ids}
    if not wanted:
        raise ValueError("Name at least one job")
    ends: dict[int, datetime] = {}
    with _venus_csv(Path(raw_dir)).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["job_id"] not in wanted:
                continue
            finish = _time(row["end_time"])
            if finish is None or int(row["job_id"]) in ends:
                raise ValueError(f"Job {row['job_id']} has no unique recorded end")
            ends[int(row["job_id"])] = finish
    missing = sorted(wanted - {str(job_id) for job_id in ends})
    if missing:
        raise ValueError(f"Jobs missing from the trace: {missing[:5]}")
    return ends


def last_recorded_end(raw_dir: Path, job_ids: Iterable[int]) -> datetime:
    """The latest recorded end time, in the trace's naive clock, among the given Venus jobs."""
    return max(recorded_end_times(raw_dir, job_ids).values())
