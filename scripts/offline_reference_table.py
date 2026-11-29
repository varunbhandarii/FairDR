"""Score every policy against the offline references, from offline_reference.py's outputs.

Each FOLDER holds one JSON per instance, as offline_reference.py writes it for one engine
setting. For each instance, the table gives R1's forked and global M1, the R2 lower bounds
(plain, with the resume rule and with the admission rule) with their solver status, R1's
global M1 minus the best bound, and per policy the global and forked M1 with the excess
over R1 and the ratio to R1 where R1 is positive. A policy below R1 is flagged: it would be
a defect in R1. Writes Markdown to standard output.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

BOUNDS = ("r2", "r2_without_resume_rule", "r2_with_admission_rule")

# Exact fractions exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)


def table(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    r1f, r1g = Fraction(d["r1"]["m1_forked"]), Fraction(d["r1"]["m1_global"])
    bounds = {k: Fraction(d[k]["lower_bound"]) for k in BOUNDS}
    best = max(bounds.values())
    described = ", ".join(f"{k} {float(v):.4f} ({d[k]['status']})" for k, v in bounds.items())
    lines = [
        f"### {d['instance']['name']}: {d['jobs']} jobs, {len(d['events'])} events",
        "",
        f"R1 forked {float(r1f):.4f}, global {float(r1g):.4f} ({d['r1']['leaves']} leaves); "
        f"R2 bounds {described}; R1 global minus best bound {float(r1g - best):.4f}.",
        "",
        "| Policy | Valid | Global M1 | Excess over R1 | Ratio to R1 | Forked M1 | Forked excess |",
        "|---|---|---|---|---|---|---|",
    ]
    scored = sorted(
        (Fraction(p["m1_global"]), Fraction(p["m1_forked"]), name, p["valid"])
        for name, p in d["policies"].items()
    )
    for g, f, name, valid in scored:
        ratio = f"{float(g / r1g):.3f}" if r1g > 0 else "n/a"
        flag = " (below R1)" if g < r1g or f < r1f else ""
        lines.append(
            f"| {name} | {valid} | {float(g):.4f} | {float(g - r1g):.4f}{flag} | {ratio} "
            f"| {float(f):.4f} | {float(f - r1f):.4f} |"
        )
    return [*lines, ""]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+", help="One folder per engine setting")
    args = parser.parse_args(argv)
    for folder in args.folders:
        print(f"## {folder.name}\n")
        for path in sorted(folder.glob("*.json")):
            print("\n".join(table(path)))


if __name__ == "__main__":
    main()
