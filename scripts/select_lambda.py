"""Choose Reprieve's (eta, lambda) for the exploratory lambda study on the selection seeds.

Each RUNS argument is a runs.csv of an ungated analysis on the selection seeds (0 to 19)
together with the checkpoint-cost value lambda (``lambda_per_gpu_ms``) its Reprieve runs
used, as ``LAMBDA=PATH``. Cells are Reprieve's labels ``fairdr eta=1``, ``eta=2`` and
``eta=4`` at each lambda. A cell is admissible when its mean wasted GPU-hours (M6) is at
most --bound (1.10 times M6 of eta = 0 at the default lambda, the rule that chose the
default eta). The best admissible cell has the lowest mean M1, and SE is its per-seed M1
standard deviation over sqrt(n). Among admissible cells with mean M1 at most best + SE, the
choice is the one with the largest lambda, then the smallest eta, the one closest to the
default setting. Prints every cell and a last line ``CHOSEN eta lambda``; exits 3 when the
choice is the default setting (eta 1, lambda 0.000001), so no test is needed.
"""

import argparse
import csv
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

DEFAULT = ("1", "0.000001")
ETAS = ("1", "2", "4")
SEEDS = range(20)

# Exact fractions over many jobs exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)


@dataclass(frozen=True)
class Cell:
    eta: str
    lam: str
    mean_m1: Fraction
    mean_m6: Fraction
    se_m1: float


def read_cells(path: Path, lam: str) -> dict[tuple[str, str], dict[int, tuple[Fraction, Fraction]]]:
    cells: dict[tuple[str, str], dict[int, tuple[Fraction, Fraction]]] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            label = row["label"]
            eta = label.removeprefix("fairdr eta=")
            if not label.startswith("fairdr eta=") or eta not in ETAS:
                continue
            if row["valid"] != "true" or row["gate"] != "none":
                raise ValueError(f"{path}: run {row['run_id']} is invalid or gated")
            seed = int(row["root_seed"])
            if seed not in SEEDS:
                continue
            per_seed = cells.setdefault((eta, lam), {})
            if seed in per_seed:
                raise ValueError(f"{path}: two runs of eta={eta} for seed {seed}")
            per_seed[seed] = (Fraction(row["M1"]), Fraction(row["M6_wasted_gpu_h"]))
    return cells


def summarize(per_seed: dict[int, tuple[Fraction, Fraction]], eta: str, lam: str) -> Cell:
    m1 = [v[0] for v in per_seed.values()]
    n = len(m1)
    mean_m1 = sum(m1, Fraction(0)) / n
    mean_m6 = sum((v[1] for v in per_seed.values()), Fraction(0)) / n
    sd = math.sqrt(float(sum((x - mean_m1) ** 2 for x in m1) / (n - 1)))
    return Cell(eta, lam, mean_m1, mean_m6, sd / math.sqrt(n))


def choose(cells: Sequence[Cell], bound: Fraction) -> tuple[Cell, Cell, float]:
    """Return the chosen cell, the best admissible cell and the one-SE limit."""
    admissible = [c for c in cells if c.mean_m6 <= bound]
    if not admissible:
        raise ValueError("No admissible cell")
    best = min(admissible, key=lambda c: c.mean_m1)
    limit = float(best.mean_m1) + best.se_m1
    near = [c for c in admissible if float(c.mean_m1) <= limit]
    chosen = max(near, key=lambda c: (Fraction(c.lam), -int(c.eta)))
    return chosen, best, limit


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="LAMBDA=PATH of a runs.csv")
    parser.add_argument("--bound", type=Fraction, default=Fraction("14.78"), help="M6 bound")
    args = parser.parse_args(argv)
    data: dict[tuple[str, str], dict[int, tuple[Fraction, Fraction]]] = {}
    for spec in args.runs:
        lam, _, path = spec.partition("=")
        Fraction(lam)  # must be a number; kept as written
        data.update(read_cells(Path(path), lam))
    if any(len(v) != len(SEEDS) for v in data.values()):
        parser.exit(2, f"Every cell needs {len(SEEDS)} seeds\n")
    cells = [summarize(v, eta, lam) for (eta, lam), v in data.items()]
    print("eta,lambda,mean_M1,mean_M6,se_M1,admissible")
    for c in sorted(cells, key=lambda c: (Fraction(c.lam), int(c.eta))):
        mark = "yes" if c.mean_m6 <= args.bound else "no"
        print(f"{c.eta},{c.lam},{float(c.mean_m1):.4f},{float(c.mean_m6):.4f},{c.se_m1:.4f},{mark}")
    chosen, best, limit = choose(cells, args.bound)
    print(
        f"best eta={best.eta} lambda={best.lam} mean M1 {float(best.mean_m1):.4f}"
        f" + SE {best.se_m1:.4f} = {limit:.4f}"
    )
    print(f"CHOSEN {chosen.eta} {chosen.lam}")
    if (chosen.eta, chosen.lam) == DEFAULT:
        sys.exit(3)


if __name__ == "__main__":
    main()
