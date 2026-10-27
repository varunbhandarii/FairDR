"""Figures from a burden-spread analysis folder (the output of analyze_burden_spread.py).

Writes two figures into a new OUT folder, each as PNG and PDF:

- tenant_slowdown: each tenant's attributed slowdown x_u under every policy, one dot per
  seed, with the seed mean and its 95 percent bootstrap interval;
- event_burden: the seed mean of direct burden per quota GPU for each event, stacked by
  tenant.

Values are read from tenants.csv as exact fractions; plotting converts them to floats.
Needs the analysis dependency group (matplotlib).
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.metrics.stats import paired_bootstrap

# Exact fractions summed over 30 seeds can exceed the default 4,300-digit limit on
# integer text conversion; the outputs keep every digit.
sys.set_int_max_str_digits(0)

HOUR_MS = 3_600_000


def read_tenants(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows: list[dict[str, Any]] = list(csv.DictReader(stream))
    for row in rows:
        row["seed"] = int(row["seed"])
        row["x"] = Fraction(row["x"])
        row["direct_by_event"] = {
            int(event): Fraction(value)
            for event, value in json.loads(row["direct_by_event"]).items()
        }
    return rows


def slowdown_series(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, list[Fraction]]]:
    """{policy: {tenant: [x_u per seed, in seed order]}}."""
    series: dict[str, dict[str, list[Fraction]]] = defaultdict(lambda: defaultdict(list))
    for row in sorted(rows, key=lambda row: (row["policy"], row["tenant"], row["seed"])):
        series[row["policy"]][row["tenant"]].append(row["x"])
    return series


def event_burden(rows: Sequence[dict[str, Any]]) -> dict[str, dict[int, dict[str, Fraction]]]:
    """{policy: {event: {tenant: seed mean of that event's D_u, in ms}}}.

    A seed in which an event charged a tenant nothing counts as zero, so every mean is over
    all of the policy's seeds.
    """
    by_policy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_policy[row["policy"]].append(row)
    result: dict[str, dict[int, dict[str, Fraction]]] = {}
    for policy, policy_rows in sorted(by_policy.items()):
        events = sorted({event_id for row in policy_rows for event_id in row["direct_by_event"]})
        tenants = sorted({row["tenant"] for row in policy_rows}, key=lambda t: t.encode("utf-8"))
        seeds = len({row["seed"] for row in policy_rows})
        result[policy] = {
            event_id: {
                tenant: sum(
                    (
                        row["direct_by_event"].get(event_id, Fraction(0))
                        for row in policy_rows
                        if row["tenant"] == tenant
                    ),
                    Fraction(0),
                )
                / seeds
                for tenant in tenants
            }
            for event_id in events
        }
    return result


def make_figures(analysis: Path, out: Path) -> list[Path]:
    """Draw both figures into the new folder ``out``; returns the written files."""
    import matplotlib  # pyright: ignore[reportMissingImports]

    matplotlib.use("Agg")
    from matplotlib import pyplot  # pyright: ignore[reportMissingImports]

    rows = read_tenants(analysis / "tenants.csv")
    tenants = sorted({row["tenant"] for row in rows}, key=lambda tenant: tenant.encode("utf-8"))
    out.mkdir(parents=True, exist_ok=False)
    written: list[Path] = []

    series = slowdown_series(rows)
    policies = sorted(series)
    width = 0.8 / len(policies)
    figure, axis = pyplot.subplots(figsize=(max(6.0, 1.6 * len(tenants) + 2), 4))
    for index, policy in enumerate(policies):
        offset = (index - (len(policies) - 1) / 2) * width
        for position, tenant in enumerate(tenants):
            values = series[policy][tenant]
            centre = position + offset
            steps = max(1, len(values) - 1)
            axis.scatter(
                [centre + width * 0.3 * (k / steps - 0.5) for k in range(len(values))],
                [float(value) for value in values],
                s=10,
                alpha=0.5,
                color=f"C{index}",
                label=policy if position == 0 else None,
            )
            interval = paired_bootstrap(values, comparison_id=f"figure.x.{policy}.{tenant}")
            estimate = float(interval.estimate)
            axis.errorbar(
                [centre],
                [estimate],
                yerr=[[estimate - interval.lower], [interval.upper - estimate]],
                fmt="o",
                color=f"C{index}",
                markeredgecolor="black",
                capsize=4,
            )
    axis.set_xticks(range(len(tenants)), tenants)
    axis.set_ylabel("Attributed slowdown $x_u$")
    axis.set_title(
        "Attributed slowdown per tenant\n(dots: seeds; markers: mean with 95% bootstrap interval)",
        fontsize=10,
    )
    axis.axhline(0, color="grey", linewidth=0.8)
    axis.legend()
    figure.tight_layout()
    written += _save(figure, out / "tenant_slowdown")
    pyplot.close(figure)

    burden = event_burden(rows)
    figure, axes = pyplot.subplots(
        1, len(burden), figsize=(4 * len(burden) + 1, 4), sharey=True, squeeze=False
    )
    for axis, (policy, events) in zip(axes[0], burden.items(), strict=True):
        labels = [f"Event {event_id}" for event_id in events]
        bottom = [0.0] * len(events)
        for index, tenant in enumerate(tenants):
            heights = [float(events[e].get(tenant, Fraction(0))) / HOUR_MS for e in events]
            axis.bar(labels, heights, bottom=bottom, color=f"C{index}", label=tenant)
            bottom = [low + height for low, height in zip(bottom, heights, strict=True)]
        axis.set_title(policy)
    axes[0][0].set_ylabel("Direct burden per quota GPU (h, seed mean)")
    axes[0][-1].legend(title="Tenant", loc="upper left", bbox_to_anchor=(1.02, 1))
    figure.tight_layout()
    written += _save(figure, out / "event_burden")
    pyplot.close(figure)
    return written


def _save(figure: Any, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for path in paths:
        figure.savefig(path, dpi=200)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path, help="Folder written by analyze_burden_spread.py")
    parser.add_argument("--out", type=Path, required=True, help="New folder for the figures")
    args = parser.parse_args(argv)
    for path in make_figures(args.analysis, args.out):
        print(path)


if __name__ == "__main__":
    main()
