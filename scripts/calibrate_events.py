"""Calibrate weekday-cluster event targets from zero-event reference runs.

The calendar is two clusters of consecutive weekdays, placed by date from the window start;
every event must end before the run configuration's horizon. Example for the full window:

    uv run python scripts/calibrate_events.py --references data/results
        --config configs/scenarios/venus_full_all15.yaml
        --output data/interim/events_venus_full.csv

For the two-day sample, pass --window-start 2020-09-21 --cluster-starts 2020-09-21
2020-09-22 --first-day 2020-09-21 --frequency 2 with its own configuration.

--seeds N calibrates seeds 0 to N - 1; add --first-seed A for seeds A to A + N - 1, which
need zero-event references of exactly those seeds. --depth-percent takes any depth
strictly between 0 and 100 with at most two decimals, such as 23.8 for the 2-hour
duration-scaled depth; the target arithmetic stays in exact integers.
"""

import argparse
import csv
import hashlib
import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from pydantic import ValidationError

from fairdr.config import RunConfig, load_config
from fairdr.experiments.identity import canonical_config
from fairdr.experiments.single import history_bytes
from fairdr.workload.events import (
    DEPTH_PERCENT,
    DURATION_HOURS,
    FREQUENCIES,
    NOTICE_MINUTES,
    CalendarSpec,
    CalibratedEvent,
    calibrate_targets,
    cluster_calendar,
    write_calibrated_events_csv,
)

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_FIELDS = ("workload_path", "topology", "policy", "power", "checkpoint", "engine")
DEPTH_TEXT = re.compile(r"([0-9]+)(?:\.([0-9]{1,2})0*)?")
"""A depth in percent: ASCII digits with at most two decimals, trailing zeros aside."""


def depth_basis_points(depth_percent: int | Decimal | str) -> int:
    """A depth in percent as exact integer basis points (hundredths of a percent).

    The depth must lie strictly between 0 and 100 percent with at most two decimals, such
    as the grid's 25 (2500) or the duration-scaled 23.8 (2380). Text and decimals are read
    digit by digit, never through a float, and floats are refused.
    """
    if type(depth_percent) is int:
        text = str(depth_percent)
    elif isinstance(depth_percent, Decimal):
        text = format(depth_percent, "f")
    elif isinstance(depth_percent, str):
        text = depth_percent
    else:
        raise TypeError("Give the depth as an integer, a Decimal or text, not a float")
    match = DEPTH_TEXT.fullmatch(text)
    if match is None:
        raise ValueError(f"Depth {text!r} percent must be a number with at most two decimals")
    whole, decimals = match.groups()
    basis_points = int(whole) * 100 + int((decimals or "").ljust(2, "0"))
    if not 0 < basis_points < 10_000:
        raise ValueError(f"Depth {text} percent must lie strictly between 0 and 100")
    return basis_points


def depth_argument(text: str) -> Decimal:
    """The --depth-percent value, checked by ``depth_basis_points``."""
    try:
        depth_basis_points(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return Decimal(text)


def reference_fields(configuration: dict) -> dict | None:
    """The settings that shape a zero-event reference, validated and canonically dumped.

    EASY dispatch reads the scheduler's estimates, so under it the estimate rule shapes the
    reference too. Arrival shaking moves the seed's arrivals, so a shaken configuration
    matches only references made with the shake, of the same seed. Returns None for a
    configuration this code cannot validate, which therefore cannot match.
    """
    try:
        config = RunConfig.model_validate(configuration)
    except ValidationError:
        return None
    document = json.loads(canonical_config(config))
    fields = {field: document[field] for field in REFERENCE_FIELDS}
    # Without events no head is deferred, so backfill behind deferred heads cannot shape a
    # reference (canonical_config already drops it from an event-free configuration).
    fields["engine"] = {k: v for k, v in fields["engine"].items() if k != "deferred_backfill"}
    if config.engine.dispatch == "easy":
        fields["scheduler_estimate"] = config.workload.scheduler_estimate
    if config.workload.arrival_shake:
        fields["arrival_shake"] = True
    return fields


def load_reference(
    seed: int,
    root: Path,
    expected_horizon_ms: int,
    expected: RunConfig | None = None,
    expected_inputs_sha256: str | None = None,
    expected_history_sha256: str | None = None,
):
    """Load the one zero-event reference for a seed made with the expected settings.

    Both sides are compared after validation, so defaults left out of a YAML file and
    equivalent spellings match the complete configuration a run manifest records. When
    ``expected_inputs_sha256`` is given, the reference must also have used that workload
    and the scheduler history ``expected_history_sha256`` (None for a run that read none),
    so EASY references that differ only in their history are told apart.
    """
    matches = []
    wanted = None if expected is None else reference_fields(expected.model_dump(mode="json"))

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

        if configuration.get("root_seed") != seed or configuration.get("events"):
            continue
        if configuration.get("horizon_ms") != expected_horizon_ms:
            continue
        if wanted is not None and reference_fields(configuration) != wanted:
            continue

        if expected_inputs_sha256 is not None:
            identity = manifest.get("identity", {})
            if identity.get("inputs_sha256") != expected_inputs_sha256:
                continue
            if identity.get("history_sha256") != expected_history_sha256:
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


def calibrate(
    config_path: Path,
    references: Path,
    spec: CalendarSpec,
    window_start: date,
    seeds: int,
    depth_percent: int | Decimal | str,
    *,
    root: Path = ROOT,
    first_seed: int = 0,
) -> tuple[CalibratedEvent, ...]:
    """Targets for seeds ``first_seed`` to ``first_seed + seeds - 1`` from references made
    with ``config_path``; ``depth_percent`` is read by ``depth_basis_points``.

    Each seed's rows depend only on its own reference, so a range of seeds gives exactly
    the rows of any wider range that contains it.
    """
    if seeds <= 0:
        raise ValueError("seeds must be positive")
    if first_seed < 0:
        raise ValueError("first_seed must be nonnegative")
    basis_points = depth_basis_points(depth_percent)
    config = load_config(config_path)
    workload = root / config.workload_path
    if not workload.is_file():
        raise ValueError(f"Workload file does not exist: {workload}")
    inputs_sha256 = hashlib.sha256(workload.read_bytes()).hexdigest()
    history = history_bytes(root, config)
    history_sha256 = None if history is None else hashlib.sha256(history).hexdigest()
    calendar = cluster_calendar(spec, window_start, config.horizon_ms)

    def reference_runner(seed: int):
        return load_reference(
            seed, references, config.horizon_ms, config, inputs_sha256, history_sha256
        )

    calibrated = calibrate_targets(
        calendar=calendar,
        seeds=range(first_seed, first_seed + seeds),
        reference_runner=reference_runner,
        depth_basis_points=basis_points,
    )
    if len(calibrated) != seeds * len(calendar):
        raise ValueError(f"Expected {seeds * len(calendar)} calibrated events")
    return calibrated


def main(argv: list[str] | None = None) -> None:
    anchor = CalendarSpec()
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Run configuration the zero-event references were made with",
    )
    parser.add_argument("--references", type=Path, default=Path("data/results"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/events_calibrated.csv"))
    parser.add_argument(
        "--seeds",
        type=int,
        default=30,
        help="Number of seeds: FIRST_SEED to FIRST_SEED + SEEDS - 1",
    )
    parser.add_argument("--first-seed", type=int, default=0, help="First seed (default 0)")
    parser.add_argument(
        "--window-start",
        type=date.fromisoformat,
        default=date(2020, 9, 1),
        help="Date of the workload window's time zero, trace-local midnight",
    )
    parser.add_argument("--frequency", type=int, choices=FREQUENCIES, default=anchor.frequency)
    parser.add_argument(
        "--depth-percent",
        type=depth_argument,
        default=Decimal(25),
        metavar="PERCENT",
        help="Depth as a share of the reference draw, strictly between 0 and 100 with at most "
        f"two decimals (sweep grid: {', '.join(map(str, DEPTH_PERCENT))}; default 25)",
    )
    parser.add_argument(
        "--duration-hours", type=int, choices=DURATION_HOURS, default=anchor.duration_hours
    )
    parser.add_argument(
        "--notice-minutes", type=int, choices=NOTICE_MINUTES, default=anchor.notice_minutes
    )
    parser.add_argument("--start-hour", type=int, default=anchor.start_hour)
    parser.add_argument(
        "--cluster-starts",
        type=date.fromisoformat,
        nargs=2,
        default=list(anchor.cluster_starts),
        metavar="DATE",
    )
    parser.add_argument("--first-day", type=date.fromisoformat, default=anchor.first_day)
    parser.add_argument("--end-before", type=date.fromisoformat, default=anchor.end_before)
    args = parser.parse_args(argv)
    spec = CalendarSpec(
        frequency=args.frequency,
        duration_hours=args.duration_hours,
        notice_minutes=args.notice_minutes,
        start_hour=args.start_hour,
        cluster_starts=(args.cluster_starts[0], args.cluster_starts[1]),
        first_day=args.first_day,
        end_before=args.end_before,
    )
    try:
        calibrated = calibrate(
            args.config,
            args.references,
            spec,
            args.window_start,
            args.seeds,
            args.depth_percent,
            first_seed=args.first_seed,
        )
    except (ValueError, OSError) as error:
        parser.exit(2, f"Calibration unavailable: {error}\n")
    write_calibrated_events_csv(calibrated, args.output)
    last = args.first_seed + args.seeds - 1
    print(
        f"Generated {len(calibrated)} calibrated events for {args.seeds} seeds "
        f"({args.first_seed} to {last})"
    )
    print(f"Depth {args.depth_percent}%, output {args.output}")


if __name__ == "__main__":
    main()
