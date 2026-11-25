"""Reprieve's prediction-free fallback on a sample, per prediction scenario.

At every callback the policy's fallback mode is compared with the rule recomputed from the
engine's own record of finished jobs: the most recent N completions by (finish, job ID),
mean relative residual |predicted - observed| / max(observed, floor) strictly above the
threshold with at least m samples. Counts trigger callbacks, switches into fallback and
disagreements per run, and the residual range on each side of the threshold. Writes
runs.csv and summary.md to a new OUT folder.
"""

import argparse
import csv
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.config import RunConfig, load_config
from fairdr.core import engine
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.experiments.sweep import load_calendar
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobState
from fairdr.policies.api import Action, ClusterView
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.workload.adapter import HeliosSliceAdapter

SCENARIOS: dict[str, dict[str, Any]] = {
    "exact": {"prediction_error": "0"},
    "0.10": {"prediction_error": "0.1"},
    "0.25": {"prediction_error": "0.25"},
    "0.50": {"prediction_error": "0.5"},
    "1.00": {"prediction_error": "1"},
    "heavy tail": {"prediction_error": "0", "heavy_tail": True},
    "early termination": {"prediction_error": "0", "early_termination": True},
}


@dataclass
class Recorder:
    """FairDR, recording (time, fallback mode, window job IDs) after each callback."""

    policy: FairDR
    seen: list[tuple[int, bool, tuple[int, ...]]] = field(default_factory=list)

    @property
    def name(self) -> str:
        return self.policy.name

    def init_state(self, tenants: Sequence[TenantSpec]) -> FairDRState:
        return self.policy.init_state(tenants)

    def _record(self, view: ClusterView, state: FairDRState) -> None:
        window = tuple(entry.job_id for entry in state.completions)
        self.seen.append((view.now_ms, state.prediction_fallback, window))

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        actions, state = self.policy.on_signal(view, event, state)
        self._record(view, state)
        return actions, state

    def on_headroom(
        self, view: ClusterView, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        actions, state = self.policy.on_headroom(view, state)
        self._record(view, state)
        return actions, state

    def on_charge(self, charge: DirectCharge, state: FairDRState) -> FairDRState:
        return self.policy.on_charge(charge, state)


def one_run(task: tuple[str, str, str, int]) -> dict[str, Any]:
    config_path, events_path, scenario, seed = task
    raw = load_config(Path(config_path)).model_dump()
    raw["root_seed"] = seed
    raw["power"]["drain_empty_nodes"] = True
    raw["policy"]["name"] = "fairdr"
    raw["workload"] = {**raw.get("workload", {}), **SCENARIOS[scenario]}
    config = RunConfig.model_validate(raw)
    scoring = config.policy.scoring
    jobs = HeliosSliceAdapter.for_config(config).load(Path(config.workload_path), root_seed=seed)
    inputs = build_engine_inputs(config, jobs, load_calendar(Path(events_path))[seed])
    recorder = Recorder(FairDR(scoring))
    sim = engine.create_sim(inputs, recorder)
    engine.run_until(sim, inputs.horizon_ms)
    specs = {job.job_id: job for job in inputs.jobs}
    finished = sorted(
        (observation.finish_ms, observation.job_id)
        for observation in engine.observe_jobs(sim)
        if observation.state is JobState.DONE and observation.finish_ms is not None
    )
    floor = scoring.slowdown_floor_ms
    threshold = Fraction(scoring.residual_threshold)
    triggers = switches = disagreements = window_mismatches = 0
    above: list[Fraction] = []
    below: list[Fraction] = []
    previous = False
    first: int | None = None
    for time_ms, mode, window in recorder.seen:
        recent = [job_id for finish, job_id in finished if finish <= time_ms][
            -scoring.residual_window :
        ]
        window_mismatches += tuple(recent) != window
        residual: Fraction | None = None
        if len(recent) >= scoring.residual_min_samples:
            residual = sum(
                (
                    Fraction(
                        abs(specs[job_id].predicted_service_ms - specs[job_id].service_ms),
                        max(specs[job_id].service_ms, floor),
                    )
                    for job_id in recent
                ),
                Fraction(0),
            ) / len(recent)
        expected = residual is not None and residual > threshold
        disagreements += expected != mode
        if residual is not None:
            (above if expected else below).append(residual)
        triggers += mode
        switches += mode and not previous
        if mode and first is None:
            first = time_ms
        previous = mode
    return {
        "scenario": scenario,
        "seed": seed,
        "callbacks": len(recorder.seen),
        "fallback_callbacks": triggers,
        "switches_into_fallback": switches,
        "first_trigger_h": "" if first is None else f"{first / 3_600_000:.2f}",
        "disagreements": disagreements,
        "window_mismatches": window_mismatches,
        "min_residual_in_fallback": f"{float(min(above)):.4f}" if above else "",
        "max_residual_in_normal": f"{float(max(below)):.4f}" if below else "",
        "mispredicted_jobs": sum(job.predicted_service_ms != job.service_ms for job in inputs.jobs),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/scenarios/venus_top5_2day.yaml")
    parser.add_argument("--events", default="data/interim/events_venus_top5_2day.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    tasks = [(args.config, args.events, name, seed) for name in SCENARIOS for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one_run, tasks))
    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Scenario | Fallback callbacks / callbacks | Switches into fallback, per seed "
        "| Disagreements | Window mismatches | Min residual in fallback "
        "| Max residual in normal mode (with >= m samples) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in SCENARIOS:
        mine = [row for row in rows if row["scenario"] == name]
        lows = [float(r["min_residual_in_fallback"]) for r in mine if r["min_residual_in_fallback"]]
        highs = [float(r["max_residual_in_normal"]) for r in mine if r["max_residual_in_normal"]]
        cells = [
            name,
            f"{sum(r['fallback_callbacks'] for r in mine)} / {sum(r['callbacks'] for r in mine)}",
            ", ".join(str(r["switches_into_fallback"]) for r in mine),
            str(sum(r["disagreements"] for r in mine)),
            str(sum(r["window_mismatches"] for r in mine)),
            f"{min(lows):.4f}" if lows else "n/a",
            f"{max(highs):.4f}" if highs else "n/a",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    summary = "\n".join(lines) + "\n"
    (args.out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
