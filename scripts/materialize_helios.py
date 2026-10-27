"""Create the five-tenant Venus sample from the locally downloaded trace."""

import argparse
import json
from pathlib import Path

from fairdr.workload.helios import materialize_slice


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/helios"))
    parser.add_argument("--output", type=Path, default=Path("data/interim/venus_top5_2day.csv"))
    parser.add_argument("--start", default="2020-09-21 00:00:00")
    parser.add_argument("--end", default="2020-09-23 00:00:00")
    parser.add_argument(
        "--full", action="store_true", help="Use the full September 1–27 window and all tenants"
    )
    args = parser.parse_args()
    if args.full:
        args.start, args.end = "2020-09-01 00:00:00", "2020-09-27 00:00:00"
        args.output = Path("data/interim/venus_full.csv")
        # All surviving tenants are ranked, so an upper bound of 100 includes them all.
        top_k = 100
    else:
        top_k = 5
    meta = materialize_slice(args.raw_dir, args.start, args.end, args.output, top_k=top_k)
    print(json.dumps(meta, indent=2))
    if not args.full:
        assert meta["row_count"] == 514, f"Expected 514 jobs; found {meta['row_count']}"
        assert meta["counts"] == {"new": 437, "running_carry": 73, "queued_carry": 4}, meta[
            "counts"
        ]
    else:
        assert meta["row_count"] == 23997, f"Expected 23,997 jobs; found {meta['row_count']}"


if __name__ == "__main__":
    main()
