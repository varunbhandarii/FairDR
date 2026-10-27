"""Calibrate per-seed curtailment targets for the two-day Venus calendar from reference runs.

Reads every exported zero-event run under REFERENCES (one per seed), takes each event's
reference draw just before its start, and writes the calibrated calendar CSV.
"""

import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from fairdr.workload.events import (
    calibrate_targets,
    daily_calendar,
    write_calibrated_events_csv,
)

REFERENCE_ROOT = Path("data/results")
OUTPUT = Path("data/interim/events_venus_top5_2day.csv")


def reference_runner(seed: int):
    """Load the reference transitions and provenance for one seed."""
    matches = []

    for directory in REFERENCE_ROOT.iterdir():
        if not directory.is_dir():
            continue

        manifest_path = directory / "manifest.json"
        transitions_path = directory / "transitions.csv"

        if not manifest_path.exists() or not transitions_path.exists():
            continue

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if manifest["configuration"]["root_seed"] == seed:
            if manifest["configuration"]["events"]:
                continue
            matches.append((manifest, transitions_path))

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one zero-event reference run for seed {seed}; found {len(matches)}"
        )

    manifest, transitions_path = matches[0]

    with transitions_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    if not rows:
        raise ValueError(f"No transitions found for seed {seed}")

    initial_power_w = int(rows[0]["power_before_w"])

    transitions = [
        SimpleNamespace(
            record_id=int(row["record_id"]),
            time_ms=int(row["time_ms"]),
            power_after_w=int(row["power_after_w"]),
        )
        for row in rows
    ]

    return (
        transitions,
        initial_power_w,
        manifest["identity"]["run_id"],
    )


def main() -> None:
    global REFERENCE_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=REFERENCE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, default=30, help="Seeds 0 to SEEDS - 1")
    parser.add_argument("--depth-permille", type=int, default=250)
    args = parser.parse_args()
    REFERENCE_ROOT = args.references
    calendar = daily_calendar(
        start_day=0,
        end_day=2,
        start_hour=14,
        duration_hours=3,
        notice_minutes=30,
    )

    calibrated = calibrate_targets(
        calendar=calendar,
        seeds=range(args.seeds),
        reference_runner=reference_runner,
        depth_permille=args.depth_permille,
    )

    if len(calibrated) != 2 * args.seeds:
        raise ValueError(f"Expected {2 * args.seeds} calibrated events, got {len(calibrated)}")

    write_calibrated_events_csv(calibrated, args.output)

    print(f"Generated {len(calibrated)} calibrated events")
    print(f"Saved to: {args.output}")

    for event in calibrated[:2]:
        print(
            f"Seed {event.seed}, Event {event.event_id}: "
            f"P_ref={event.reference_power_w} W, "
            f"target={event.target_w} W"
        )


if __name__ == "__main__":
    main()
