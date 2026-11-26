"""Gated headline metrics of exported runs with forked attribution, with a summary.

RESULTS is a run folder or a folder of run folders (a sweep output root). Zero-event
references are read from --references (default: RESULTS). Each run's workload slice is
read from --data-root (default: the current directory) and must hash to the run's inputs.
Writes runs.csv, tenants.csv, tests.csv, paired.csv, summary.json and summary.md to a new
OUT folder; each records the gate and the slowdown floor tau.

--gate none counts every indirect harm (A* = A + R), for runs exported with the
counterfactual branch only (no shakes or placebos). A testing gate refuses runs exported
without the branches it reads. One analysis is one experiment: runs that differ in any
setting other than the policy and eta are refused rather than pooled.

--tau-ms recomputes every slowdown-based metric with that floor, max(R_j, tau), at analysis
time; by default tau is the floor the runs were configured with (slowdown_floor_ms). The
policies scored with their configured floor whatever tau is. Each run reports the share of
M1 contributed by its worst tenant's jobs shorter than tau.

M1 is paired with --baseline as the primary Holm family. M2 to M6, Jain, the tenant
fair-share slowdown (tenant by tenant) and the worst fair-share slowdown get the same paired
analysis, one Holm family per metric, reported for reading only.

The checks read the runs' manifests only. Runs are then read one at a time, and each
reference's observations once for all the runs it serves, so memory is bounded by one run
and its reference per worker rather than by the folder. --workers N computes the per-run
headlines in N processes; the outputs are the same.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fairdr.experiments.headline import analyze_folder, write_headline
from fairdr.metrics.placebo import GATES

# Exact fractions over many jobs can exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)


def positive_ms(text: str) -> int:
    """A positive whole number of milliseconds."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of ms") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number of ms")
    return value


def positive_count(text: str) -> int:
    """A positive whole number."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value <= 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive number")
    return value


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="A run folder or a folder of run folders")
    parser.add_argument("--references", type=Path, help="Folder of zero-event reference runs")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True, help="New folder for the outputs")
    parser.add_argument("--baseline", default="throughput-greedy", help="Label paired against")
    parser.add_argument(
        "--gate",
        choices=GATES,
        default="shaken",
        help="Gate indirect harm by the shaken-pair sign test (default), the 1 s floor or the "
        "dose-matched floor (a specificity diagnostic that also removes real harm), or not "
        "at all (none: every indirect harm counts, for runs without shakes or placebos)",
    )
    parser.add_argument(
        "--tau-ms",
        type=positive_ms,
        help="Slowdown floor tau in ms for every slowdown-based metric, applied at analysis "
        "time only (default: the runs' configured slowdown_floor_ms)",
    )
    parser.add_argument(
        "--workers",
        type=positive_count,
        default=1,
        help="Processes computing the per-run headlines, each holding one run and its "
        "reference at a time (default 1); the outputs do not depend on it",
    )
    args = parser.parse_args(argv)
    try:
        headlines = analyze_folder(
            args.results,
            args.references,
            args.data_root,
            gate=args.gate,
            tau_ms=args.tau_ms,
            workers=args.workers,
        )
        write_headline(headlines, args.out, baseline=args.baseline)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Analysis unavailable: {error}\n")
    print(
        f"{len(headlines)} runs, gate {args.gate}, tau {headlines[0].tau_ms} ms: wrote {args.out}"
    )


if __name__ == "__main__":
    main()
