"""Markdown tables of the secondary comparisons, for the report and the results pages.

SECDIR is the output folder of secondary_comparisons.py (pairs.csv, trends.csv, means.csv).
Writes two files into it:

- tables.md: every family (mean difference, sign counts, paired t and BCa intervals,
  permutation and Holm-adjusted p-values), every trend and every mean;
- cells.md: per calendar cell (block C) and model cell (block E), Reprieve's mean M1,
  Reprieve minus each core baseline, and each primary arm's change from the anchor (M1,
  and M6 for block E). Values with Holm-adjusted p at most 0.05 are bold.
"""

import argparse
import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

R, TG, PEP, HYPP = (
    "fairdr eta=1",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
)
C_ORDER = (
    "depth05", "depth10", "depth15", "depth40", "dur1", "dur2", "dur6", "dur10", "notice0",
    "notice10", "notice120", "freq2", "freq4", "freq10", "scaled2h", "scaled4h", "scaled6h",
    "scaled10h", "pos09", "pos10", "pos11",
)  # fmt: skip
E_ORDER = (
    "ckpt10", "ckpt60", "ckpt180", "stall-low", "stall-high", "restore-low", "restore-high",
    "host900", "nodrain", "est-recorded",
)  # fmt: skip


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def num(text: str, digits: int = 1) -> str:
    return "" if text == "" else f"{float(text):.{digits}f}"


def pval(text: str) -> str:
    if text == "":
        return ""
    value = float(text)
    return f"{value:.2g}" if value < 0.001 else f"{value:.3f}"


def all_tables(sec: Path) -> str:
    lines: list[str] = []
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in read(sec / "pairs.csv"):
        groups[(r["family"], r["metric"])].append(r)
    for (family, metric), rs in groups.items():
        lines += [f"### {family}, {metric}", ""]
        lines.append(
            "| Comparison | Seeds | Mean difference | + / - / 0 | t 95% | BCa 95% "
            "| Permutation p | Holm p |"
        )
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in rs:
            if r["identical"] == "true":
                lines.append(f"| {r['comparison']} | {r['n']} | identical | | | | | |")
                continue
            lines.append(
                f"| {r['comparison']} | {r['n']} | {num(r['mean_diff'], 2)} "
                f"| {r['plus']} / {r['minus']} / {r['zero']} "
                f"| [{num(r['t_lo'])}, {num(r['t_hi'])}] "
                f"| [{num(r['bca_lo'])}, {num(r['bca_hi'])}] "
                f"| {pval(r['perm_p'])} | {pval(r['holm_p'])} |"
            )
        lines.append("")
    lines += ["### Trends (Page's L)", ""]
    lines.append("| Set | Test | Levels | L | p | Share against | Order | Holm p in set |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in read(sec / "trends.csv"):
        lines.append(
            f"| {r['set']} | {r['test']} | {r['levels']} | {r['page_L']} | {pval(r['p'])} "
            f"| {r['against']} | {r['order']} | {pval(r['holm_p_in_set'])} |"
        )
    lines += ["", "### Means", ""]
    lines.append("| Table | Arm | Runs | Mean M1 | Mean M2 | Mean M6 | Worst tenant (seeds) |")
    lines.append("|---|---|---|---|---|---|---|")
    for r in read(sec / "means.csv"):
        lines.append(
            f"| {r['table']} | {r['label']} | {r['runs']} | {num(r['mean_M1'])} "
            f"| {num(r['mean_M2'])} | {num(r['mean_M6'], 2)} | {r['worst_tenant_counts']} |"
        )
    return "\n".join(lines) + "\n"


def cell_tables(sec: Path) -> str:
    pairs = {(r["family"], r["metric"], r["comparison"]): r for r in read(sec / "pairs.csv")}
    means = {(r["table"], r["label"]): r for r in read(sec / "means.csv")}

    def key(label: str) -> str:
        return label.replace(" ", "_").replace("=", "_")

    def cell(family: str, metric: str, comparison: str) -> str:
        r = pairs.get((family, metric, comparison))
        if r is None:
            return "n/a"
        if r["identical"] == "true":
            return "identical"
        value = f"{float(r['mean_diff']):+.1f}"
        return f"**{value}**" if float(r["holm_p"]) <= 0.05 else value

    lines: list[str] = []
    for block, order in (("C", C_ORDER), ("E", E_ORDER)):
        lines += [f"#### Block {block}: Reprieve against the core baselines in each cell (M1)", ""]
        lines.append(
            "| Cell | Reprieve mean M1 | P1 throughput-greedy | P2 per-event proportional "
            "| P3 HyPP-style |"
        )
        lines.append("|---|---|---|---|---|")
        for c in order:
            m = means.get((f"{block}-{c}", R))
            mean = f"{float(m['mean_M1']):.1f}" if m else "n/a"
            p = [cell(f"{block}.P", "M1", f"{c}.{key(b)}") for b in (TG, PEP, HYPP)]
            lines.append(f"| {c} | {mean} | " + " | ".join(p) + " |")
        lines.append("")
        metrics = [("M1", "M1")] + ([("M6_wasted_gpu_h", "M6")] if block == "E" else [])
        for metric, short in metrics:
            lines += [
                f"#### Block {block}: change from the anchor "
                f"({short}, cell minus anchor, same seeds)",
                "",
            ]
            lines.append(
                "| Cell | Reprieve | throughput-greedy | per-event proportional | HyPP-style |"
            )
            lines.append("|---|---|---|---|---|")
            for c in order:
                family = f"{block}.cell-minus-anchor"
                v = [cell(family, metric, f"{c}.{key(a)}") for a in (R, TG, PEP, HYPP)]
                lines.append(f"| {c} | " + " | ".join(v) + " |")
            lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("secdir", type=Path, help="Output folder of secondary_comparisons.py")
    args = parser.parse_args(argv)
    (args.secdir / "tables.md").write_text(all_tables(args.secdir), encoding="utf-8")
    (args.secdir / "cells.md").write_text(cell_tables(args.secdir), encoding="utf-8")
    print(f"Wrote tables.md and cells.md to {args.secdir}")


if __name__ == "__main__":
    main()
