"""Calibrate Phase 3 weekday-cluster events from zero-event reference runs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from fairdr.workload.events import calibrate_targets, write_calibrated_events_csv
from fairdr.workload.phase3_calendar import weekday_cluster_calendar

DAY_MS = 86_400_000


def load_reference(
    seed: int,
    root: Path,
    expected_horizon_ms: int,
    expected_configuration: dict | None = None,
    expected_inputs_sha256: str | None = None,
):
    """Load one compatible zero-event reference run for a seed."""
    matches = []

    if not root.is_dir():
        raise FileNotFoundError(f"Reference directory does not exist: {root}")

    for directory in root.iterdir():
        if not directory.is_dir():
            continue

        manifest_path = directory / "manifest.json"
        transitions_path = directory / "transitions.csv"

        if not manifest_path.is_file() or not transitions_path.is_file():
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        configuration = manifest["configuration"]

        if configuration["root_seed"] != seed:
            continue
        if configuration["events"]:
            continue
        if int(configuration["horizon_ms"]) != expected_horizon_ms:
            continue

        if expected_configuration is not None:
            fields = (
                "workload_path",
                "topology",
                "policy",
                "power",
                "checkpoint",
                "engine",
            )

            if any(
                configuration.get(field) != expected_configuration.get(field) for field in fields
            ):
                continue

        if expected_inputs_sha256 is not None:
            if manifest.get("identity", {}).get("inputs_sha256") != expected_inputs_sha256:
                continue

        matches.append((manifest, transitions_path))

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one compatible zero-event reference for "
            f"seed {seed}; found {len(matches)}. "
            "Check the reference horizon and configuration."
        )

    manifest, transitions_path = matches[0]

    with transitions_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError(f"Empty transitions file: {transitions_path}")

    initial_power_w = int(rows[0]["power_before_w"])

    transitions = [
        SimpleNamespace(
            record_id=int(row["record_id"]),
            time_ms=int(row["time_ms"]),
            power_after_w=int(row["power_after_w"]),
        )
        for row in rows
    ]

    return transitions, initial_power_w, manifest["identity"]["run_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--references",
        type=Path,
        default=Path("data/results/phase3_reference"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/interim/events_phase3.csv"),
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Expected Phase 3 reference-run YAML configuration",
    )
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--days", type=int, default=26)
    parser.add_argument("--first-weekday", type=int, default=1)
    parser.add_argument("--frequency", type=int, choices=(2, 4, 6, 10), default=6)
    parser.add_argument("--depth-percent", type=int, choices=(5, 10, 15, 25, 40), default=25)
    parser.add_argument("--duration-hours", type=int, choices=(1, 2, 4, 6, 10), default=4)
    parser.add_argument("--notice-minutes", type=int, choices=(0, 10, 30, 120), default=30)
    parser.add_argument("--start-hour", type=int, default=15)
    args = parser.parse_args()
    import yaml

    expected_configuration = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if not isinstance(expected_configuration, dict):
        parser.error("--config must contain a YAML configuration mapping")

    if not expected_configuration.get("workload_path"):
        parser.error("--config must specify workload_path")

    repo_root = Path(__file__).resolve().parents[1]
    workload_path = Path(expected_configuration["workload_path"])

    if not workload_path.is_absolute():
        workload_path = repo_root / workload_path

    if not workload_path.is_file():
        parser.error(f"Workload file does not exist: {workload_path}")

    expected_inputs_sha256 = hashlib.sha256(workload_path.read_bytes()).hexdigest()

    if int(expected_configuration.get("horizon_ms", -1)) != args.days * DAY_MS:
        parser.error("--config horizon_ms must match --days")

    if args.seeds <= 0:
        parser.error("--seeds must be positive")

    calendar = weekday_cluster_calendar(
        first_weekday=args.first_weekday,
        days_in_window=args.days,
        frequency=args.frequency,
        start_hour=args.start_hour,
        duration_hours=args.duration_hours,
        notice_minutes=args.notice_minutes,
    )

    expected_horizon_ms = args.days * DAY_MS

    def reference_runner(seed: int):
        return load_reference(
            seed,
            args.references,
            expected_horizon_ms,
            expected_configuration,
            expected_inputs_sha256,
        )

    calibrated = calibrate_targets(
        calendar=calendar,
        seeds=range(args.seeds),
        reference_runner=reference_runner,
        depth_permille=args.depth_percent * 10,
    )

    expected_count = args.seeds * len(calendar)
    if len(calibrated) != expected_count:
        raise ValueError(f"Expected {expected_count} calibrated events, got {len(calibrated)}")

    write_calibrated_events_csv(calibrated, args.output)

    print(f"Generated {len(calibrated)} calibrated events")
    print(f"Seeds: {args.seeds}")
    print(f"Events per seed: {len(calendar)}")
    print(f"Curtailment depth: {args.depth_percent}%")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
