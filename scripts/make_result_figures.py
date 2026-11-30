"""The study's result figures, from the gathered analysis tables and the secondary comparisons.

TABLES is the folder gather_analysis_tables.py writes (one folder per analysis with its
runs.csv); PAIRS is the pairs.csv of secondary_comparisons.py. Writes into a new OUT folder,
each as PNG and PDF sized for a 6.5-inch text width:

- harm_waste_anchor: mean worst-tenant attributed slowdown (M1) against mean wasted
  GPU-hours (M6) for every policy on the anchor calendar (seeds 20 to 59: block A's ungated
  primary arms, the other arms, the checkpoint-cost ablation and, when present, the lambda
  study's chosen setting);
- harm_waste_selection: the same axes on the selection seeds 0 to 19: Reprieve's eta grid at
  the default lambda, the lambda study's cells when present and the waste bound;
- primary_sensitivity: Reprieve minus each core baseline in M1 with 95 percent paired t
  intervals, on the primary analysis and on each sensitivity setting;
- cells_p1: Reprieve minus throughput-greedy in M1 with 95 percent t intervals in every
  calendar and model cell, filled where the Holm-adjusted p-value is at most 0.05.

Values are exact fractions in the tables; plotting converts them to floats. Needs the
analysis dependency group (matplotlib).
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from statistics import fmean
from typing import Any

from fairdr.metrics.inference import t_interval

csv.field_size_limit(2**31 - 1)
# Exact fractions over many jobs exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)

R, TG, PEP, HYPP = (
    "fairdr eta=1",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
)
SHORT = {
    R: "Reprieve",
    TG: "throughput-greedy",
    PEP: "per-event proportional",
    HYPP: "HyPP-style",
    "astraea-style": "Astraea-style",
    "fixed-priority": "fixed priority",
    "round-robin-burden": "round-robin burden",
    "equal-cap": "equal cap",
    "random-victim": "random victim",
    "themis-style": "Themis-style",
    "hypp-no-memory": "HyPP, no memory",
    "hypp-decayed": "HyPP, decayed",
    "horizon-planner": "horizon planner",
    "least-debt-first": "least-debt-first",
    "water-filling": "water-filling",
}
SETTINGS = (
    ("Primary (gated, τ = 10 s)", "A-primary"),
    ("Ungated", "A-ungated"),
    ("Blocked backfill", "G1"),
    ("Unshaken trace", "G2-anchor"),
    ("12 h window", "G3"),
    ("τ = 5 s", "A-tau5s"),
    ("τ = 60 s", "A-tau60s"),
    ("τ = 600 s", "A-tau600s"),
)
BOUND = 14.78  # M6 bound of the eta rule: 1.10 times M6 of eta = 0 at the default lambda
# Label offsets in points and alignment where points crowd: on the anchor figure by display
# name, on the selection figure by label
ANCHOR_LABELS = {
    "Reprieve": (6, -11, "left"),
    "throughput-greedy": (4, 8, "left"),
    "HyPP-style": (6, 3, "left"),
    "per-event proportional": (6, -10, "left"),
    "round-robin burden": (-6, 6, "right"),
    "Themis-style": (6, -3, "left"),
    "throughput-greedy, λ = 0": (6, -10, "left"),
    "Reprieve, λ = 0": (-8, 3, "right"),
}
GRID_LABELS = {
    "fairdr eta=16": (3, 3, "left"),
    "fairdr eta=1024": (-3, 3, "right"),
    "fairdr eta=256": (-3, -1, "right"),
    "fairdr eta=8": (3, -4, "left"),
    "fairdr eta=4": (3, -9, "left"),
    "least-debt-first": (-3, -10, "right"),
    "water-filling": (-3, 2, "right"),
}


def rows(tables: Path, name: str) -> list[dict[str, str]]:
    path = tables / name / "runs.csv"
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def means(
    tables: Path, name: str, seeds: range, label: str | None = None
) -> dict[str, tuple[float, float]]:
    """Mean M1 and M6 per label over the given seeds."""
    found: dict[str, list[tuple[Fraction, Fraction]]] = {}
    for row in rows(tables, name):
        if int(row["root_seed"]) in seeds and (label is None or row["label"] == label):
            pair = (Fraction(row["M1"]), Fraction(row["M6_wasted_gpu_h"]))
            found.setdefault(row["label"], []).append(pair)
    return {
        lab: (fmean(float(v[0]) for v in vals), fmean(float(v[1]) for v in vals))
        for lab, vals in found.items()
    }


def paired(tables: Path, name: str, baseline: str) -> list[Fraction]:
    per: dict[str, dict[int, Fraction]] = {}
    for row in rows(tables, name):
        per.setdefault(row["label"], {})[int(row["root_seed"])] = Fraction(row["M1"])
    a, b = per[R], per[baseline]
    return [a[s] - b[s] for s in sorted(set(a) & set(b))]


def harm_waste_anchor(pyplot: Any, tables: Path, out: Path) -> None:
    figure, axis = pyplot.subplots(figsize=(6.5, 3.6))
    anchor = range(20, 60)
    # (name, M6, M1, colour, labelled): the core arms, round-robin burden, Themis-style and
    # every Reprieve variant are labelled; the other arms are grey dots
    points: list[tuple[str, float, float, str, bool]] = []
    for label, (m1, m6) in means(tables, "A-ungated", anchor).items():
        points.append((SHORT.get(label, label), m6, m1, "C0" if label == R else "C7", True))
    for label, (m1, m6) in means(tables, "A2", anchor).items():
        named = label in ("round-robin-burden", "themis-style")
        points.append((SHORT.get(label, label), m6, m1, "C7", named))
    for label, (m1, m6) in means(tables, "E-lambda0", anchor).items():
        name = f"{SHORT.get(label, label)}, λ = 0"
        points.append((name, m6, m1, "C3" if label == R else "C7", True))
    for label, (m1, m6) in means(tables, "L-test", anchor).items():
        points.append((f"Reprieve, selected λ ({label})", m6, m1, "C2", True))
    for name, m6, m1, colour, named in points:
        axis.scatter(m6, m1, color=colour, s=30 if named else 16, zorder=3)
        if named:
            dx, dy, align = ANCHOR_LABELS.get(name, (4, 2, "left"))
            axis.annotate(name, (m6, m1), fontsize=7, xytext=(dx, dy), ha=align,
                          textcoords="offset points")  # fmt: skip
    axis.scatter([], [], color="C7", s=16, label="other arms")
    axis.legend(fontsize=7, loc="lower left")
    axis.set_xlabel("Mean wasted GPU-hours (M6)", fontsize=8)
    axis.set_ylabel("Mean worst-tenant attributed slowdown (M1)", fontsize=8)
    axis.set_title("Anchor calendar, seeds 20 to 59", fontsize=8.5)
    axis.tick_params(labelsize=7.5)
    figure.tight_layout()
    save(pyplot, figure, out / "harm_waste_anchor")


def harm_waste_selection(pyplot: Any, tables: Path, out: Path) -> None:
    figure, axis = pyplot.subplots(figsize=(6.5, 3.6))
    selection = range(20)
    grid = means(tables, "B", selection)
    etas = sorted(
        (int(lab.split("=")[1]), v) for lab, v in grid.items() if lab.startswith("fairdr")
    )
    axis.scatter([v[1] for _, v in etas], [v[0] for _, v in etas], color="C0", s=20,
                 label="Reprieve, η grid at λ = 10⁻⁶", zorder=3)  # fmt: skip
    for eta, (m1, m6) in etas:
        dx, dy, align = GRID_LABELS.get(f"fairdr eta={eta}", (3, 2, "left"))
        axis.annotate(f"η={eta}", (m6, m1), fontsize=7, xytext=(dx, dy), ha=align,
                      textcoords="offset points")  # fmt: skip
    for label, (m1, m6) in grid.items():
        if not label.startswith("fairdr"):
            dx, dy, align = GRID_LABELS.get(label, (3, -8, "left"))
            axis.scatter(m6, m1, color="C7", s=24, zorder=3)
            axis.annotate(SHORT.get(label, label), (m6, m1), fontsize=7, xytext=(dx, dy),
                          ha=align, textcoords="offset points")  # fmt: skip
    for colour, (tag, lam) in zip(
        ("C1", "C2", "C4", "C3"),
        (("lam3e-7", "3×10⁻⁷"), ("lam1e-7", "10⁻⁷"), ("lam1e-8", "10⁻⁸"), ("lam0", "0")),
        strict=True,
    ):
        cells = means(tables, f"L-{tag}", selection)
        if cells:
            ordered = sorted((int(lab.split("=")[1]), v) for lab, v in cells.items())
            axis.plot([v[1] for _, v in ordered], [v[0] for _, v in ordered], "-s", ms=4,
                      color=colour, label=f"Reprieve, η = 1, 2, 4 at λ = {lam}")  # fmt: skip
            first, (m1, m6) = ordered[0]
            axis.annotate(f"η={first}", (m6, m1), fontsize=6, color=colour, xytext=(-4, -2),
                          ha="right", textcoords="offset points")  # fmt: skip
    axis.axvline(BOUND, color="k", lw=0.8, ls="--")
    axis.text(BOUND, axis.get_ylim()[1], " waste bound", fontsize=7, va="top")
    axis.set_xlabel("Mean wasted GPU-hours (M6)", fontsize=8)
    axis.set_ylabel("Mean worst-tenant attributed slowdown (M1)", fontsize=8)
    axis.set_title("Selection seeds 0 to 19", fontsize=8.5)
    axis.tick_params(labelsize=7.5)
    axis.legend(fontsize=6.5, loc="lower left")
    figure.tight_layout()
    save(pyplot, figure, out / "harm_waste_selection")


def primary_sensitivity(pyplot: Any, tables: Path, out: Path) -> None:
    figure, axes = pyplot.subplots(1, 3, figsize=(6.5, 3.0), sharey=True)
    settings = [(title, name) for title, name in SETTINGS if rows(tables, name)]
    for axis, baseline in zip(axes, (TG, PEP, HYPP), strict=True):
        for y, (_, name) in enumerate(settings):
            diffs = paired(tables, name, baseline)
            interval = t_interval(diffs)
            mean = float(sum(diffs, Fraction(0)) / len(diffs))
            low = mean if interval.lower is None else interval.lower
            high = mean if interval.upper is None else interval.upper
            colour = "C0" if y == 0 else "C7"
            axis.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", color=colour,
                          ms=3.5, capsize=2)  # fmt: skip
        axis.axvline(0, color="k", lw=0.8)
        axis.set_title(f"Reprieve minus\n{SHORT[baseline]}", fontsize=7.5)
        axis.tick_params(labelsize=7)
    axes[0].set_yticks(range(len(settings)), [title for title, _ in settings], fontsize=7)
    axes[0].invert_yaxis()
    figure.supxlabel("Difference in mean M1 (negative favours Reprieve)", fontsize=7.5)
    figure.tight_layout()
    save(pyplot, figure, out / "primary_sensitivity")


def cells_p1(pyplot: Any, pairs: Path, out: Path) -> None:
    with pairs.open(newline="", encoding="utf-8") as stream:
        found = [
            r
            for r in csv.DictReader(stream)
            if r["family"] in ("C.P", "E.P") and r["comparison"].endswith(".throughput-greedy")
        ]
    figure, axis = pyplot.subplots(figsize=(6.5, 8))
    for y, r in enumerate(found):
        mean, low, high = float(r["mean_diff"]), float(r["t_lo"]), float(r["t_hi"])
        significant = float(r["holm_p"]) <= 0.05
        colour = "C0" if r["family"] == "C.P" else "C1"
        axis.errorbar(mean, y, xerr=[[mean - low], [high - mean]], fmt="o", ms=4, capsize=2,
                      color=colour, mfc=colour if significant else "white")  # fmt: skip
    names = [r["comparison"].removesuffix(".throughput-greedy") for r in found]
    axis.set_yticks(range(len(found)), names, fontsize=7)
    axis.invert_yaxis()
    axis.axvline(0, color="k", lw=0.8)
    axis.set_xlabel("Reprieve minus throughput-greedy, mean M1 (negative favours Reprieve)")
    axis.set_title("Calendar cells (blue) and model cells (orange); filled: Holm p ≤ 0.05",
                   fontsize=9)  # fmt: skip
    figure.tight_layout()
    save(pyplot, figure, out / "cells_p1")


def save(pyplot: Any, figure: Any, stem: Path) -> None:
    for suffix in (".png", ".pdf"):
        figure.savefig(stem.with_suffix(suffix), dpi=200)
    pyplot.close(figure)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("tables", type=Path, help="Gathered analysis tables")
    parser.add_argument("pairs", type=Path, help="pairs.csv of secondary_comparisons.py")
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    args = parser.parse_args(argv)
    import matplotlib  # pyright: ignore[reportMissingImports]

    matplotlib.use("Agg")
    from matplotlib import pyplot  # pyright: ignore[reportMissingImports]

    args.out.mkdir(parents=True, exist_ok=False)
    harm_waste_anchor(pyplot, args.tables, args.out)
    harm_waste_selection(pyplot, args.tables, args.out)
    primary_sensitivity(pyplot, args.tables, args.out)
    cells_p1(pyplot, args.pairs, args.out)
    print(f"Wrote the four result figures to {args.out}")


if __name__ == "__main__":
    main()
