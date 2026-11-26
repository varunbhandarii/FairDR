"""Gated headline metrics of exported runs with forked attribution, with a summary.

RESULTS is a run folder or a folder of run folders (a sweep output root). Zero-event
references are read from --references (default: RESULTS). Each run's workload slice is
read from --data-root (default: the current directory) and must hash to the run's inputs.
Writes runs.csv, tenants.csv, tests.csv, summary.json and summary.md to a new OUT folder;
each records the gate.

--gate none counts every indirect harm (A* = A + R), for runs exported with the
counterfactual branch only (no shakes or placebos). A testing gate refuses runs exported
without the branches it reads. One analysis is one experiment: runs that differ in any
setting other than the policy and eta are refused rather than pooled.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fairdr.experiments.headline import analyze_runs, load_folder, write_headline
from fairdr.metrics.placebo import GATES

# Exact fractions over many jobs can exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)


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
    args = parser.parse_args(argv)
    try:
        runs = load_folder(args.results)
        references = load_folder(args.references) if args.references else runs
        headlines = analyze_runs(runs, references, args.data_root, gate=args.gate)
        write_headline(headlines, args.out, baseline=args.baseline)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Analysis unavailable: {error}\n")
    print(f"{len(headlines)} runs, gate {args.gate}: wrote {args.out}")


if __name__ == "__main__":
    main()
