"""Evaluate attribution windows from one long branch per event and apply the window rule.

RUNS is a run folder or a folder of run folders. For each run with an attribution
export, the run is re-simulated from its manifest and hashed workload slice (under
--data-root) with a window reaching the next notice or the horizon, and each tenant-event
pair's attributed delay and re-synchronization are read off the waiting-GPU step
functions for W = 1, 3, 6 and 12 hours after the event's end and to the next notice. The
rule keeps 12 hours when at least 95 percent of GPU-weighted |A| comes from pairs whose
branches agreed for the last hour; otherwise it takes the next longer passing window.
Writes windows.csv (per run and window) and summary.md to a new OUT folder.
"""

import argparse
import csv
import sys
from collections import defaultdict
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

from fairdr.config import RunConfig
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.headline import label, load_folder, rebuild_inputs
from fairdr.experiments.inputs import build_policy
from fairdr.metrics.window import WindowOption, choose_window, evaluate_windows

LONG_WINDOW_MS = 10**15
"""Longer than any horizon, so each window runs to the next notice or the horizon."""
HOUR_MS = 3_600_000


def _name(window_ms: int | None) -> str:
    return "next notice" if window_ms is None else f"{window_ms // HOUR_MS} h"


def _combine(options: Sequence[Sequence[WindowOption]]) -> tuple[WindowOption, ...]:
    combined: list[WindowOption] = []
    for column in zip(*options, strict=True):
        total = sum(option.total_abs_gpu_ms for option in column)
        synced = sum(option.resynchronized_abs_gpu_ms for option in column)
        combined.append(
            WindowOption(
                column[0].window_ms,
                total,
                synced,
                Fraction(synced, total) if total else None,
                sum(option.pairs for option in column),
                sum(option.resynchronized_pairs for option in column),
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
            )
        )
        for run in sorted(runs, key=lambda item: item.manifest["identity"]["run_id"]):
            inputs = rebuild_inputs(run, args.data_root)
            config = RunConfig.model_validate(run.configuration)
            policy = build_policy(config, inputs.tenants, config.root_seed)
            result = run_attribution(inputs, policy, window_ms=LONG_WINDOW_MS)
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
                    )
                )
            print(f"{label(run)} seed {run.root_seed}: done", flush=True)
    everything = _combine(
        [options for runs_options in by_label.values() for options in runs_options]
    )
    chosen = choose_window(everything)
    lines = [
        "# Attribution window from one long branch",
        "",
        "Share of GPU-weighted |A(u,e)| from tenant-event pairs whose branches' waiting GPUs "
        "agreed over the last hour of the window, pooled over runs.",
        "",
        "| Window | " + " | ".join(sorted(by_label)) + " | All runs | Re-synchronized pairs |",
        "|---|" + "---|" * (len(by_label) + 2),
    ]
    per_label = {name: _combine(items) for name, items in by_label.items()}
    for index, option in enumerate(everything):
        cells = []
        for name in sorted(by_label):
            share = per_label[name][index].share
            cells.append("n/a" if share is None else f"{float(share):.4f}")
        share = option.share
        lines.append(
            f"| {_name(option.window_ms)} | "
            + " | ".join(cells)
            + f" | {'n/a' if share is None else f'{float(share):.4f}'} "
            + f"| {option.resynchronized_pairs} / {option.pairs} |"
        )
    lines += [
        "",
        f"Rule: keep 12 h if its share is at least 0.95, else the next longer passing window. "
        f"Chosen: **{_name(chosen.window_ms)}**.",
        "",
    ]
    (args.out / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"Chosen window: {_name(chosen.window_ms)}; wrote {args.out}")


if __name__ == "__main__":
    sys.set_int_max_str_digits(0)
    main()
