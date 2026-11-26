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
        "dose-matched floor (a specificity diagnostic that also removes real harm)",
    )
    args = parser.parse_args(argv)
    try:
        runs = load_folder(args.results)
        references = load_folder(args.references) if args.references else runs
        headlines = analyze_runs(runs, references, args.data_root, gate=args.gate)
        write_headline(headlines, args.out, baseline=args.baseline)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Analysis unavailable: {error}\n")
    print(f"{len(headlines)} runs: wrote {args.out}")
    unshaken = sum(
        1
        for headline in headlines
        if headline.run.attribution is not None and headline.run.attribution.shake_k == 0
    )
    if args.gate == "shaken" and unshaken:
        print(
            f"Warning: {unshaken} runs were exported without shakes, so the shaken gate "
            "gates out all their indirect harm; rerun them with shakes or use --gate floor",
            file=sys.stderr,
        )
    undosed = sum(
        1
        for headline in headlines
        if headline.run.attribution is not None and headline.run.attribution.dose_k == 0
    )
    if args.gate == "dose" and undosed:
        print(
            f"Warning: {undosed} runs were exported without dose-matched placebos, so the "
            "dose gate gates out all their indirect harm",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
