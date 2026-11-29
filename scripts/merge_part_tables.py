"""Merge the per-run tables of analyses of disjoint parts of one family into one analysis folder.

Each PART is an output folder of analyze_gated_headline.py (runs.csv, tenants.csv, tests.csv)
for a disjoint set of the family's runs (a seed range, or the runs one node finished),
analysed with the same references, gate and floor. A run's rows depend only on the run and
its zero-event reference, so the parts' rows are the rows one analysis of all the runs
writes. That analysis lists runs in run-identity order and keeps each run's tenant and test
rows together in their own order; OUT receives the three tables in that order, written as
the analyzer writes them (csv module, "\\n" line ends). The summary is then written by
summarize_headline_tables.py OUT --runs ... --references ...

Refuses differing headers, a run in more than one part, two runs of one label and seed (a
run's identity includes its sweep file's hash, so the same configuration swept from two
sweep files has two identities), and tenant or test rows of runs missing from runs.csv.
"""

import argparse
import csv
from collections.abc import Sequence
from pathlib import Path

csv.field_size_limit(2**31 - 1)
TABLES = ("runs.csv", "tenants.csv", "tests.csv")


def read(path: Path) -> tuple[list[str], list[list[str]]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream)
        return next(reader), list(reader)


def merge(out: Path, parts: Sequence[Path]) -> dict[str, int]:
    """Write the merged tables to the new folder OUT; return the row count of each table."""
    if len(parts) < 2:
        raise ValueError("Give at least two parts")
    runs: set[str] = set()
    merged: dict[str, tuple[list[str], list[list[str]]]] = {}
    for name in TABLES:
        header: list[str] | None = None
        rows: list[list[str]] = []
        for part in parts:
            found, part_rows = read(part / name)
            if header is None:
                header = found
            elif found != header:
                raise ValueError(f"{part / name}: header differs from {parts[0] / name}")
            rows += part_rows
        assert header is not None
        key = header.index("run_id")
        if name == "runs.csv":
            ids = [row[key] for row in rows]
            if len(set(ids)) != len(ids):
                raise ValueError("A run is in more than one part")
            label, seed = header.index("label"), header.index("root_seed")
            pairs = [(row[label], row[seed]) for row in rows]
            if len(set(pairs)) != len(pairs):
                raise ValueError("Two runs share a label and seed")
            runs = set(ids)
        elif any(row[key] not in runs for row in rows):
            raise ValueError(f"{name}: rows of runs missing from runs.csv")
        rows.sort(key=lambda row: row[key])  # stable: each run's rows keep their order
        merged[name] = (header, rows)
    out.mkdir(parents=True, exist_ok=False)
    for name, (header, rows) in merged.items():
        with (out / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    return {name: len(rows) for name, (_, rows) in merged.items()}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New folder for the merged tables")
    parser.add_argument("parts", type=Path, nargs="+", help="Analysis folders of the parts")
    args = parser.parse_args(argv)
    try:
        counts = merge(args.out, args.parts)
    except (ValueError, OSError) as error:
        parser.exit(2, f"Merge refused: {error}\n")
    for name, count in counts.items():
        print(f"{name}: {count} rows from {len(args.parts)} parts")


if __name__ == "__main__":
    main()
