"""Create the five-tenant Venus sample, or the full window, from the locally downloaded trace."""

import argparse
import json
from pathlib import Path

from fairdr.workload.helios import materialize_slice

SAMPLE = Path("data/interim/venus_top5_20200921.csv")
FULL = Path("data/interim/venus_full.csv")
EXPECTED = {
    "sample": {"row_count": 514, "counts": {"new": 437, "running_carry": 73, "queued_carry": 4}},
    "full": {
        "row_count": 23_997,
        "counts": {"new": 23_860, "running_carry": 126, "queued_carry": 11},
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/helios"))
    parser.add_argument("--output", type=Path, help=f"Default {SAMPLE}, or {FULL} with --full")
    parser.add_argument("--start", help="Default 2020-09-21 00:00:00, or 2020-09-01 with --full")
    parser.add_argument("--end", help="Default 2020-09-23 00:00:00, or 2020-09-27 with --full")
    parser.add_argument(
        "--full", action="store_true", help="Use 1 to 26 September 2020 and every tenant"
    )
    args = parser.parse_args()
    if args.full:
        scope, start, end, output, top_k = "full", "2020-09-01", "2020-09-27", FULL, 100
    else:
        scope, start, end, output, top_k = "sample", "2020-09-21", "2020-09-23", SAMPLE, 5
    meta = materialize_slice(
        args.raw_dir,
        args.start or f"{start} 00:00:00",
        args.end or f"{end} 00:00:00",
        args.output or output,
        top_k=top_k,
    )
    print(json.dumps(meta, indent=2))
    if args.start is None and args.end is None:
        found = {"row_count": meta["row_count"], "counts": meta["counts"]}
        if found != EXPECTED[scope]:
            raise SystemExit(f"Slice counts differ from the recorded profile: {found}")


if __name__ == "__main__":
    main()
