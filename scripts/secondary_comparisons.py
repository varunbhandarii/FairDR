"""Paired comparisons and trend tests across analysis folders of the study.

TABLES holds one folder per analysis, named after it (for example ``A-ungated``, ``C-dur2``,
``D-e0.5``), with that analysis's runs.csv (gather_analysis_tables.py builds it). A
comparison is a paired difference per seed, d_s = sum of sign * metric(folder, label, s)
over its terms, tested with fairdr.metrics.inference.compare_family (studentized sign-flip
permutation test, paired t, BCa and bootstrap-t intervals, Wilcoxon signed-rank and
Hodges-Lehmann), Holm within its family. The seeds are those every term has, and they must
be all the seeds of the term with the fewest. Trends are Page's L (page_trend_test) with
seeds as blocks, Holm within a named set. A family or trend whose folders are missing is
skipped and listed in OUT/missing.txt.

Families: the queue-aware arm against Reprieve (B.queue-aware); Reprieve against every
other arm on the anchor (A2); each calendar and model cell against the anchor per primary
arm, and Reprieve against each core baseline per cell (C.*, E.*); the checkpoint-cost
ablation (E.lambda0-minus-anchor); the largest tenant fair-share slowdown
(A.max-rho-u, B.max-rho-u); the workload variants (F.P); the planner under prediction
error (D.*); and, when an ``L-test`` folder is present, the chosen setting of the
exploratory lambda study against the core baselines (L.test) and against Reprieve at the
default setting (L.vs-registered). Trends: each primary arm's M1 across event depth and
duration (C.depth-duration), Reprieve minus throughput-greedy across event frequency
(C.cross-event, expected decreasing) and the planner's advantage across prediction error
(D.C3.M1, D.C3.M2).

Writes OUT/pairs.csv, OUT/trends.csv, OUT/means.csv and OUT/missing.txt.
"""

import argparse
import csv
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from functools import cache
from pathlib import Path

from fairdr.metrics.inference import compare_family, page_trend_test

csv.field_size_limit(2**31 - 1)
# Exact fractions over many jobs exceed the default limit on integer text conversion.
sys.set_int_max_str_digits(0)

R, TG, PEP, HYPP, PLAN = (
    "fairdr eta=1",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
    "horizon-planner",
)
PRIMARY = (R, TG, PEP, HYPP)
CORE = (TG, PEP, HYPP)
ANCHOR = "A-ungated"
A2_ARMS = (
    "astraea-style",
    "fixed-priority",
    "round-robin-burden",
    "equal-cap",
    "random-victim",
    "themis-style",
    "hypp-no-memory",
    "hypp-decayed",
    PLAN,
)
C_CELLS = (
    "depth05", "depth10", "depth15", "depth40", "dur1", "dur2", "dur6", "dur10", "notice0",
    "notice10", "notice120", "freq2", "freq4", "freq10", "scaled2h", "scaled4h", "scaled6h",
    "scaled10h", "pos09", "pos10", "pos11",
)  # fmt: skip
E_CELLS = (
    "ckpt10", "ckpt60", "ckpt180", "stall-low", "stall-high", "restore-low", "restore-high",
    "host900", "nodrain", "est-recorded",
)  # fmt: skip
D_LEVELS = ("e0.1", "e0.25", "e0.5", "e1", "heavy", "early")

type Term = tuple[int, str, str]  # sign, folder, label
type Comparison = tuple[str, list[Term]]
type Family = tuple[str, str, list[Comparison]]  # family, metric, comparisons
type Trend = tuple[str, str, str, list[Comparison], bool]  # set, test, metric, levels, decreasing

TABLES = Path()


def _init(tables: str) -> None:
    global TABLES
    TABLES = Path(tables)


@cache
def load(table: str) -> list[dict[str, str]]:
    with (TABLES / table / "runs.csv").open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


@cache
def max_rho_u(table: str) -> dict[str, Fraction]:
    """Per run, the largest tenant fair-share slowdown (tenants.csv) where it is defined."""
    best: dict[str, Fraction] = {}
    with (TABLES / table / "tenants.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["fair_share_slowdown"]:
                value = Fraction(row["fair_share_slowdown"])
                if row["run_id"] not in best or value > best[row["run_id"]]:
                    best[row["run_id"]] = value
    return best


def values(table: str, label: str, metric: str) -> dict[int, Fraction]:
    found: dict[int, Fraction] = {}
    for row in load(table):
        if row["label"] != label:
            continue
        if row["valid"] != "true":
            raise SystemExit(f"{table}: invalid run {row['run_id']} (seed {row['root_seed']})")
        seed = int(row["root_seed"])
        if seed in found:
            raise SystemExit(f"{table}: label {label!r} has two runs for seed {seed}")
        if metric == "max_rho_u":
            found[seed] = max_rho_u(table)[row["run_id"]]
        else:
            found[seed] = Fraction(row[metric])
    if not found:
        raise SystemExit(f"{table}: no runs labelled {label!r}")
    return found


def differences(terms: list[Term], metric: str) -> dict[int, Fraction]:
    """Per-seed sum of sign * metric over the terms."""
    series = [(sign, values(table, label, metric)) for sign, table, label in terms]
    seeds = set.intersection(*(set(v) for _, v in series))
    if len(seeds) < min(len(v) for _, v in series):
        raise SystemExit(f"{terms}: a term lacks seeds the smallest term has")
    return {s: sum((sign * v[s] for sign, v in series), Fraction(0)) for s in sorted(seeds)}


def _num(value: float | Fraction | None) -> str:
    return "" if value is None else f"{float(value):.6f}"


def run_family(job: Family) -> list[list[object]]:
    family, metric, comparisons = job
    checks: set[tuple[str, str]] = set()
    data: dict[str, list[Fraction]] = {}
    for comparison_id, terms in comparisons:
        for _, table, _ in terms:
            checks |= {(r["gate"], r["window_ms"]) for r in load(table)}
        d = differences(terms, metric)
        # comparison ids key the resampling streams: letters, digits and _ . : - only
        key = f"{family}.{comparison_id}".replace(" ", "_").replace("=", "_")
        data[key] = [d[s] for s in sorted(d)]
    if len(checks) > 1:
        raise SystemExit(f"{family}: inputs mix gates or windows: {sorted(checks)}")
    out: list[list[object]] = []
    for key, r in compare_family(data).items():
        base: list[object] = [family, metric, key[len(family) + 1 :], r.n]
        if r.identical:
            out.append([*base, "true", 0, 0, 0, r.n, *[""] * 10])
            continue
        t, bca, boot = r.intervals
        bounds = (t.lower, t.upper, bca.lower, bca.upper, boot.lower, boot.upper)
        perm = r.permutation.p_value if r.permutation is not None else None
        wil = r.wilcoxon
        out.append(
            [*base, "false", _num(r.estimate), r.positive, r.negative, r.zeros]
            + [_num(perm), _num(r.holm_p), *(_num(b) for b in bounds)]
            + [
                "" if wil is None else wil.p_value,
                "" if wil is None else _num(wil.hodges_lehmann),
            ]
        )
    return out


def run_trend(job: Trend) -> list[object]:
    name, test, metric, levels, decreasing = job
    series = [differences(terms, metric) for _, terms in levels]
    seeds = sorted(set.intersection(*(set(v) for v in series)))
    if len(seeds) < min(len(v) for v in series):
        raise SystemExit(f"{name}.{test}: a level lacks seeds the smallest level has")
    sign = -1 if decreasing else 1
    result = page_trend_test([[sign * level[s] for level in series] for s in seeds])
    order = "decreasing" if decreasing else "increasing"
    return [
        name, test, metric, " < ".join(n for n, _ in levels), result.statistic,
        f"{result.p_value:.6g}", result.method, f"{float(result.against):.3f}", len(seeds), order,
    ]  # fmt: skip


def holm(pvalues: Sequence[float]) -> list[float]:
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def one(table: str, label: str) -> list[Term]:
    return [(1, table, label)]


def minus(t1: str, l1: str, t2: str, l2: str) -> list[Term]:
    return [(1, t1, l1), (-1, t2, l2)]


def plan() -> tuple[list[Family], list[Trend]]:
    """Every family and trend, with the folders each needs."""
    fam: list[Family] = []
    trends: list[Trend] = []
    for m in ("M1", "M2", "M5_useful_gpu_h", "M6_wasted_gpu_h"):
        fam.append(("B.queue-aware", m, [("queue-aware", minus("B-queue-aware", R, "B", R))]))
    for m in ("M1", "M2"):
        fam.append(("A2", m, [(arm, minus(ANCHOR, R, "A2", arm)) for arm in A2_ARMS]))
    blocks = (("C", C_CELLS, ("M1",)), ("E", E_CELLS, ("M1", "M6_wasted_gpu_h")))
    for block, cells, metrics in blocks:
        for m in metrics:
            against = [
                (f"{c}.{arm}", minus(f"{block}-{c}", arm, ANCHOR, arm))
                for c in cells
                for arm in PRIMARY
            ]
            fam.append((f"{block}.cell-minus-anchor", m, against))
        per_cell = [
            (f"{c}.{b}", minus(f"{block}-{c}", R, f"{block}-{c}", b)) for c in cells for b in CORE
        ]
        fam.append((f"{block}.P", "M1", per_cell))
    for m in ("M1", "M6_wasted_gpu_h"):
        ablation = [(arm, minus("E-lambda0", arm, ANCHOR, arm)) for arm in (R, TG)]
        fam.append(("E.lambda0-minus-anchor", m, ablation))
    fam.append(
        ("A.max-rho-u", "max_rho_u", [(b, minus("A-primary", R, "A-primary", b)) for b in CORE])
    )
    fam.append(("B.max-rho-u", "max_rho_u", [(b, minus("B", R, "B", b)) for b in (PEP, HYPP)]))
    if (TABLES / "L-test" / "runs.csv").exists():
        chosen = sorted({r["label"] for r in load("L-test")})[0]
        for m in ("M1", "M2", "M6_wasted_gpu_h"):
            fam.append(("L.test", m, [(b, minus("L-test", chosen, ANCHOR, b)) for b in CORE]))
            fam.append(("L.vs-registered", m, [("registered", minus("L-test", chosen, ANCHOR, R))]))
    variants = [
        (f"{v}.{b}", minus(f"F-{v}", R, f"F-{v}", b)) for v in ("top5", "nocancel") for b in CORE
    ]
    fam.append(("F.P", "M1", variants))
    depth = [("5", "C-depth05"), ("10", "C-depth10"), ("15", "C-depth15"), ("25", ANCHOR),
             ("40", "C-depth40")]  # fmt: skip
    dur = [("1h", "C-dur1"), ("2h", "C-dur2"), ("4h", ANCHOR), ("6h", "C-dur6"), ("10h", "C-dur10")]
    for axis, levels in (("depth", depth), ("duration", dur)):
        for arm in PRIMARY:
            steps = [(n, one(t, arm)) for n, t in levels]
            trends.append(("C.depth-duration", f"{axis}.{arm}", "M1", steps, False))
    freq = [("2", "C-freq2"), ("4", "C-freq4"), ("6", ANCHOR), ("10", "C-freq10")]
    steps = [(n, minus(t, R, t, TG)) for n, t in freq]
    trends.append(("C.cross-event", "frequency.R-minus-TG", "M1", steps, True))
    zero = {R: ANCHOR, TG: ANCHOR, PLAN: "A2"}

    def table(level: str, arm: str) -> str:
        return zero[arm] if level == "e0" else f"D-{level}"

    def advantage(level: str) -> list[Term]:
        return minus(table(level, PLAN), PLAN, table(level, TG), TG)

    for m in ("M1", "M2"):
        fam.append(("D.planner-minus-TG", m, [(lv, advantage(lv)) for lv in ("e0", *D_LEVELS)]))
        ordered = [(lv, advantage(lv)) for lv in ("e0", "e0.1", "e0.25", "e0.5", "e1")]
        trends.append((f"D.C3.{m}", "planner-minus-TG", m, ordered, False))
        change = [
            (f"{lv}.{arm}", minus(table(lv, arm), arm, zero[arm], arm))
            for lv in D_LEVELS
            for arm in (R, TG, PLAN)
        ]
        fam.append(("D.degradation", m, change))
        relative = [
            (
                lv,
                minus(table(lv, R), R, zero[R], R) + minus(zero[PLAN], PLAN, table(lv, PLAN), PLAN),
            )
            for lv in D_LEVELS
        ]
        fam.append(("D.degradation-R-minus-planner", m, relative))
        ablation = [(lv, minus(f"D-abl-{lv}", R, f"D-{lv}", R)) for lv in ("e0.5", "e1", "heavy")]
        fam.append(("D.fallback-ablation", m, ablation))
    return fam, trends


def needed(comparisons: Iterable[Comparison]) -> set[str]:
    return {table for _, terms in comparisons for _, table, _ in terms}


def write_means(out: Path, have: set[str]) -> None:
    with (out / "means.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(
            ["table", "label", "runs", "mean_M1", "mean_M2", "mean_M6", "worst_tenant_counts"]
        )
        for table in sorted(have):
            rows = load(table)
            if not rows or "label" not in rows[0]:
                continue
            for label in sorted({r["label"] for r in rows}):
                mine = [r for r in rows if r["label"] == label]

                def mean(key: str, mine: list[dict[str, str]] = mine) -> str:
                    return f"{float(sum(Fraction(r[key]) for r in mine) / len(mine)):.4f}"

                counts = Counter(r["worst_tenant"] for r in mine).most_common()
                worst = " ".join(f"{t}:{n}" for t, n in counts)
                means = [mean("M1"), mean("M2"), mean("M6_wasted_gpu_h")]
                w.writerow([table, label, len(mine), *means, worst])


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("tables", type=Path, help="Folder of analysis folders with runs.csv")
    parser.add_argument("out", type=Path, help="Output folder")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    _init(str(args.tables))
    have = {p.name for p in TABLES.iterdir() if (p / "runs.csv").exists()}
    fam, trends = plan()
    missing: list[str] = []
    fam_jobs = [job for job in fam if not needed(job[2]) - have]
    trend_jobs = [job for job in trends if not needed(job[3]) - have]
    for job in fam:
        if lack := needed(job[2]) - have:
            missing.append(f"family {job[0]} {job[1]}: {' '.join(sorted(lack))}")
    for job in trends:
        if lack := needed(job[3]) - have:
            missing.append(f"trend {job[0]} {job[1]} {job[2]}: {' '.join(sorted(lack))}")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.workers == 1:
        fam_rows = [run_family(job) for job in fam_jobs]
        trend_rows = [run_trend(job) for job in trend_jobs]
    else:
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(str(TABLES),)) as pool:
            fam_rows = list(pool.map(run_family, fam_jobs))
            trend_rows = list(pool.map(run_trend, trend_jobs))
    with (args.out / "pairs.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow([
            "family", "metric", "comparison", "n", "identical", "mean_diff", "plus", "minus",
            "zero", "perm_p", "holm_p", "t_lo", "t_hi", "bca_lo", "bca_hi", "boott_lo", "boott_hi",
            "wilcoxon_p", "hodges_lehmann",
        ])  # fmt: skip
        for rows in fam_rows:
            w.writerows(rows)
    sets: dict[str, list[int]] = {}
    for i, row in enumerate(trend_rows):
        sets.setdefault(str(row[0]), []).append(i)
    adjusted = [""] * len(trend_rows)
    for idx in sets.values():
        for i, p in zip(idx, holm([float(str(trend_rows[i][5])) for i in idx]), strict=True):
            adjusted[i] = f"{p:.6g}"
    with (args.out / "trends.csv").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow([
            "set", "test", "metric", "levels", "page_L", "p", "method", "against", "seeds",
            "order", "holm_p_in_set",
        ])  # fmt: skip
        for row, adj in zip(trend_rows, adjusted, strict=True):
            w.writerow([*row, adj])
    write_means(args.out, have)
    (args.out / "missing.txt").write_text("".join(m + "\n" for m in missing), encoding="utf-8")
    print(
        f"{len(fam_jobs)} families, {len(trend_jobs)} trends written; "
        f"{len(missing)} skipped for missing tables"
    )


if __name__ == "__main__":
    main()
