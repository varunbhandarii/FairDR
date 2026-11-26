"""Run a sweep in parallel from a clean checkout and write its results index."""

import argparse
import sys
from pathlib import Path

from fairdr.config import load_sweep
from fairdr.experiments.sweep import (
    Attribution,
    SweepFailedError,
    load_calendar,
    load_reference_draws,
    run_sweep,
    with_window,
)
from fairdr.metrics.placebo import PLACEBO_K, SHAKE_K


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="Sweep YAML: base run, seeds and grid")
    calendar = parser.add_mutually_exclusive_group()
    calendar.add_argument(
        "--events", type=Path, help="Calibrated event CSV with each seed's calendar"
    )
    calendar.add_argument("--reference", action="store_true", help="Use empty calendars")
    parser.add_argument(
        "--attribution", action="store_true", help="Add forked attribution and placebos"
    )
    parser.add_argument("--placebos", type=int, default=PLACEBO_K)
    parser.add_argument("--shakes", type=int, default=SHAKE_K, help="Shaken pairs per event")
    parser.add_argument(
        "--shake-kind",
        choices=("hold", "jitter"),
        default="hold",
        help="60 s holds from the event's end (default) or arrival jitter (sensitivity)",
    )
    parser.add_argument(
        "--dose-placebos",
        type=int,
        default=PLACEBO_K,
        help="Dose-matched placebo branches per event (a specificity diagnostic)",
    )
    parser.add_argument(
        "--window-ms",
        type=int,
        default=None,
        help="Fixed attribution window W after each event's end, for the sensitivity "
        "analysis (default: the sweep's own setting, which defaults to running each window "
        "to the next notice or the horizon)",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-root", type=Path, default=Path("data/results"))
    args = parser.parse_args()
    if args.reference and args.attribution:
        parser.error("A reference run has no events to attribute")
    try:
        sweep = load_sweep(args.sweep)
        if args.window_ms is not None:
            sweep = with_window(sweep, args.window_ms)
        index = run_sweep(
            sweep,
            args.output_root,
            workers=args.workers,
            calendar=load_calendar(args.events) if args.events else None,
            reference_draws=load_reference_draws(args.events) if args.events else None,
            reference=args.reference,
            attribution=(
                Attribution(
                    args.placebos,
                    args.shakes,
                    args.shake_kind,
                    args.dose_placebos,
                )
                if args.attribution
                else None
            ),
        )
    except SweepFailedError as error:
        print(error.index)
        for run_id, message in sorted(error.failures.items()):
            print(f"{run_id[:16]}: {message}", file=sys.stderr)
        parser.exit(1, f"{error}\n")
    except (ValueError, OSError, NotImplementedError) as error:
        parser.exit(2, f"Sweep unavailable: {error}\n")
    print(index)


if __name__ == "__main__":
    main()
