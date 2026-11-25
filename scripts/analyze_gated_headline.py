"""Gated headline metrics of exported runs with forked attribution, with a summary.

RESULTS is a run folder or a folder of run folders (a sweep output root). Zero-event
references are read from --references (default: RESULTS). Each run's workload slice is
read from --data-root (default: the current directory) and must hash to the run's inputs.
Writes runs.csv, tenants.csv, tests.csv, summary.json and summary.md to a new OUT folder.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fairdr.experiments.headline import analyze_runs, load_folder, write_headline

# Exact fractions over many jobs can exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="A run folder or a folder of run folders")
    parser.add_argument("--references", type=Path, help="Folder of zero-event reference runs")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True, help="New folder for the outputs")
    parser.add_argument("--baseline", default="throughput-greedy", help="Label paired against")
    args = parser.parse_args(argv)
    try:
        runs = load_folder(args.results)
        references = load_folder(args.references) if args.references else runs
        headlines = analyze_runs(runs, references, args.data_root)
        write_headline(headlines, args.out, baseline=args.baseline)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Analysis unavailable: {error}\n")
    print(f"{len(headlines)} runs: wrote {args.out}")


if __name__ == "__main__":
    main()
