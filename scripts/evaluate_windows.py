"""Evaluate attribution windows from one long branch per event: the re-synchronization and
late-accrual diagnostics.

RUNS is a run folder or a folder of run folders. For each run with an attribution
export, the run is re-simulated from its manifest and hashed workload slice (under
--data-root) with each window reaching the next notice or the horizon (the headline
window), and each tenant-event pair's attributed delay and re-synchronization are read off
the waiting-GPU step functions for W = 1, 3, 6 and 12 hours after the event's end and to
the next notice. A pair is re-synchronized when its branches' waiting GPUs agreed, with no
rollback, over the last hour: exactly, and within 1 percent of the larger branch (a
sensitivity). The late accrual of a pair is the part of its attributed delay that accrued
over the window's last 6 hours, A(T) - A(T - 6 h); its share is the sum of |late| over the
sum of |A(T)|, with the signed net |sum of late| alongside, and a small share means the
attribution has stopped changing. A pair whose window ends within 6 hours of the cut
counts as wholly late. Under backfill the queues can keep differing slightly while A
barely moves, so the late-accrual share, not re-synchronization, is the finality
diagnostic. The shares are diagnostics; they do not choose the window. Writes windows.csv
(per run and window) and summary.md to a new OUT folder.
"""

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from statistics import median

from fairdr.config import RunConfig
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.headline import label, load_folder, rebuild_inputs
from fairdr.experiments.inputs import build_policy
from fairdr.metrics.window import (
    LATE_ACCRUAL_MS,
    RESYNC_TOLERANCE,
    WindowOption,
    evaluate_windows,
)

HOUR_MS = 3_600_000


def _name(window_ms: int | None) -> str:
    return "next notice" if window_ms is None else f"{window_ms // HOUR_MS} h"


def _combine(options: Sequence[Sequence[WindowOption]]) -> tuple[WindowOption, ...]:
    combined: list[WindowOption] = []
    for column in zip(*options, strict=True):
        total = sum(option.total_abs_gpu_ms for option in column)
        synced = sum(option.resynchronized_abs_gpu_ms for option in column)
        tolerant = sum(option.tolerant_abs_gpu_ms for option in column)
        late_abs = sum(option.late_abs_gpu_ms for option in column)
        late_net = sum(option.late_net_gpu_ms for option in column)
        combined.append(
            WindowOption(
                column[0].window_ms,
                total,
                synced,
                Fraction(synced, total) if total else None,
                sum(option.pairs for option in column),
                sum(option.resynchronized_pairs for option in column),
                tolerant,
                Fraction(tolerant, total) if total else None,
                sum(option.tolerant_pairs for option in column),
                late_abs_gpu_ms=late_abs,
                late_share=Fraction(late_abs, total) if total else None,
                late_net_gpu_ms=late_net,
                late_net_share=Fraction(abs(late_net), total) if total else None,
            )
        )
    return tuple(combined)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    runs = [run for run in load_folder(args.runs) if run.attribution is not None]
    if not runs:
        parser.exit(2, "No run with an attribution export\n")
    args.out.mkdir(parents=True, exist_ok=False)
    by_label: dict[str, list[tuple[WindowOption, ...]]] = defaultdict(list)
    with (args.out / "windows.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "run_id",
                "label",
                "root_seed",
                "window",
                "pairs",
                "resynchronized_pairs",
                "abs_attributed_gpu_ms",
                "resynchronized_abs_gpu_ms",
                "tolerant_resynchronized_pairs",
                "tolerant_resynchronized_abs_gpu_ms",
                "late_abs_gpu_ms",
                "late_net_gpu_ms",
            )
        )
        for run in sorted(runs, key=lambda item: item.manifest["identity"]["run_id"]):
            inputs = rebuild_inputs(run, args.data_root)
            config = RunConfig.model_validate(run.configuration)
            policy = build_policy(config, inputs.tenants, config.root_seed, inputs.events)
            result = run_attribution(inputs, policy, window_ms=None)
            ends = {event.event_id: event.end_ms for event in inputs.events}
            long_windows = {
                item.window.event_id: (
                    item.window.cut_ms,
                    ends[item.window.event_id],
                    item.window.end_ms,
                )
                for item in result.windows
            }
            options = evaluate_windows(
                long_windows, result.waiting, [tenant.tenant for tenant in inputs.tenants]
            )
            by_label[label(run)].append(options)
            for option in options:
                writer.writerow(
                    (
                        run.manifest["identity"]["run_id"],
                        label(run),
                        run.root_seed,
                        _name(option.window_ms),
                        option.pairs,
                        option.resynchronized_pairs,
                        option.total_abs_gpu_ms,
                        option.resynchronized_abs_gpu_ms,
                        option.tolerant_pairs,
                        option.tolerant_abs_gpu_ms,
                        option.late_abs_gpu_ms,
                        option.late_net_gpu_ms,
                    )
                )
            print(f"{label(run)} seed {run.root_seed}: done", flush=True)
    every_run = [options for runs_options in by_label.values() for options in runs_options]
    everything = _combine(every_run)
    percent = f"{float(RESYNC_TOLERANCE) * 100:g}"
    lines = [
        "# Attribution window from one long branch",
        "",
        "Share of GPU-weighted |A(u,e)| from tenant-event pairs whose branches' waiting GPUs "
        "agreed, with no rollback, over the last hour of the window, pooled over runs: "
        f"exactly per policy and for all runs, and within {percent} percent of the larger "
        "branch for all runs. The headline window runs to the next notice or the horizon; "
        "12 h is a sensitivity. The shares are diagnostics and choose nothing.",
        "",
        "| Window | "
        + " | ".join(sorted(by_label))
        + f" | All runs | All runs, {percent}% | Re-synchronized pairs | {percent}% |",
        "|---|" + "---|" * (len(by_label) + 4),
    ]
    per_label = {name: _combine(items) for name, items in by_label.items()}
    for index, option in enumerate(everything):
        cells = []
        for name in sorted(by_label):
            share = per_label[name][index].share
            cells.append("n/a" if share is None else f"{float(share):.4f}")
        lines.append(
            f"| {_name(option.window_ms)} | "
            + " | ".join(cells)
            + f" | {_share(option.share)} | {_share(option.tolerant_share)} "
            + f"| {option.resynchronized_pairs} / {option.pairs} "
            + f"| {option.tolerant_pairs} / {option.pairs} |"
        )
    late = f"{LATE_ACCRUAL_MS // HOUR_MS} h"
    lines += [
        "",
        "## Late accrual",
        "",
        f"Share of GPU-weighted |A(u,e)| that accrued over the window's last {late}: the sum "
        f"of |A(u,e)(T) - A(u,e)(T - {late})| over the sum of |A(u,e)(T)|, pooled over runs "
        "per policy and for all runs, with the signed net |sum of late| over the same total "
        "and the median of the per-run shares. A small share means the attribution has "
        f"stopped changing. A pair whose window ends within {late} of the cut is wholly late, "
        "so short windows read 1.",
        "",
        "| Window | " + " | ".join(sorted(by_label)) + " | All runs | All runs, net | Median run |",
        "|---|" + "---|" * (len(by_label) + 3),
    ]
    for index, option in enumerate(everything):
        cells = [_share(per_label[name][index].late_share) for name in sorted(by_label)]
        per_run = [
            share for options in every_run if (share := options[index].late_share) is not None
        ]
        lines.append(
            f"| {_name(option.window_ms)} | "
            + " | ".join(cells)
            + f" | {_share(option.late_share)} | {_share(option.late_net_share)} "
            + f"| {_share(median(per_run) if per_run else None)} |"
        )
    lines.append("")
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}")


def _share(value: Fraction | None) -> str:
    return "n/a" if value is None else f"{float(value):.4f}"


if __name__ == "__main__":
    sys.set_int_max_str_digits(0)
    main()
