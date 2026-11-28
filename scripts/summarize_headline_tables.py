"""The summary of a headline analysis, written from the analysis folder's tables.

FOLDER is an output folder of analyze_gated_headline.py that holds runs.csv and
tenants.csv. --runs and --references name run folders, or folders of run folders, holding
the manifests of the analysed runs and of their zero-event references; only manifest.json
is read from them, so run folders whose large exports were removed still serve. Writes
paired.csv, summary.json and summary.md to FOLDER exactly as analyze_gated_headline.py
writes them from the same runs; none of the three may exist yet.

The per-run tables carry every value the summary reads, as exact fractions, so the summary
step can run apart from the per-run step, for example on another machine.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from fairdr.experiments.headline import read_tables, write_summary

# Exact fractions over many jobs can exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Analysis folder with runs.csv and tenants.csv")
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--references", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline", default="throughput-greedy", help="Label paired against")
    args = parser.parse_args(argv)
    try:
        headlines = read_tables(args.folder, args.runs, args.references)
        write_summary(headlines, args.folder, baseline=args.baseline)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Summary unavailable: {error}\n")
    print(f"{len(headlines)} runs: wrote the summary to {args.folder}")


if __name__ == "__main__":
    main()
