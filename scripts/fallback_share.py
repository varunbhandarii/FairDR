"""Share of Reprieve's callbacks in prediction-free fallback mode, per run of a sweep.

Run from a clean checkout at the commit that ran the sweep, as a module from the repository
root: ``uv run python -m scripts.fallback_share SWEEP EVENTS RUNS_ROOT OUT [--workers N]``.

Every fairdr run of SWEEP is replayed as the sweep runner prepares it (same configuration,
calendar, workload, history and identity) to the horizon, with the policy wrapped by
count_fallback_triggers.Recorder; the curtailed branch of an attributed run is that run. The
replay's identity and final digest must equal the stored run's
(RUNS_ROOT/<run_id[:16]>/manifest.json), so the counts are those of the analysed run. The
digest encodes the bound policy object, so it is taken with the unwrapped policy bound
again; the recorder only reads the state the policy returns. Writes one row per run:
run_id, seed, callbacks, fallback_callbacks, fallback_share, switches_into_fallback,
first_trigger_h, digest_match; exits non-zero if any replay differs from its stored run.
"""

import argparse
import csv
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

from fairdr.config import RunConfig, load_sweep
from fairdr.core import engine
from fairdr.experiments.single import (
    Provenance,
    checkout,
    effective_config,
    history_bytes,
    prepare,
)
from fairdr.experiments.sweep import load_calendar
from fairdr.policies.fairdr import FairDR
from fairdr.workload.adapter import HeliosSliceAdapter
from scripts.count_fallback_triggers import Recorder


def configs(sweep_path: str) -> list[RunConfig]:
    return [c for c in load_sweep(Path(sweep_path)).expand() if c.policy.name == "fairdr"]


def replay(task: tuple[str, str, str, int]) -> dict[str, object]:
    sweep_path, events_path, runs_root, index = task
    root, git_commit, lockfile = checkout()
    config = configs(sweep_path)[index]
    events = load_calendar(Path(events_path))[config.root_seed]
    effective = effective_config(config, events)
    workload = (root / effective.workload_path).read_bytes()
    jobs = HeliosSliceAdapter.for_config(effective).load(
        root / effective.workload_path, root_seed=effective.root_seed
    )
    provenance = Provenance(git_commit, lockfile, workload, history_bytes(root, effective))
    prepared = prepare(effective, jobs, events, provenance=provenance)
    if not isinstance(prepared.policy, FairDR):
        raise ValueError(f"Run {prepared.identity.run_id[:16]} is not a fairdr run")
    recorder = Recorder(prepared.policy)
    sim = engine.create_sim(prepared.inputs, recorder)
    engine.run_until(sim, prepared.inputs.horizon_ms)
    sim.policy = prepared.policy
    digest = engine.digest(sim).hex()
    run_id = prepared.identity.run_id
    manifest_path = Path(runs_root) / run_id[:16] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    match = manifest["identity"]["run_id"] == run_id and manifest["final_digest"] == digest
    modes = [mode for _, mode, _ in recorder.seen]
    switches = sum(1 for i, mode in enumerate(modes) if mode and (i == 0 or not modes[i - 1]))
    first = next((time_ms for time_ms, mode, _ in recorder.seen if mode), None)
    share = Fraction(sum(modes), len(modes)) if modes else Fraction(0)
    return {
        "run_id": run_id,
        "seed": effective.root_seed,
        "callbacks": len(modes),
        "fallback_callbacks": sum(modes),
        "fallback_share": f"{float(share):.6f}",
        "switches_into_fallback": switches,
        "first_trigger_h": "" if first is None else f"{first / 3_600_000:.2f}",
        "digest_match": "true" if match else "false",
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("sweep", help="Sweep YAML that produced the runs")
    parser.add_argument("events", help="Calibrated calendar CSV the sweep used")
    parser.add_argument("runs_root", help="Output root of the sweep (run folders)")
    parser.add_argument("out", type=Path, help="New CSV")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--only", type=int, help="Replay only this many runs (a timing check)")
    args = parser.parse_args(argv)
    count = len(configs(args.sweep))
    tasks = [(args.sweep, args.events, args.runs_root, i) for i in range(count)][: args.only]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(replay, tasks))
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: str(r["run_id"])))
    bad = [r["run_id"] for r in rows if r["digest_match"] != "true"]
    print(f"{len(rows)} runs replayed; digest mismatches: {len(bad)}")
    if bad:
        raise SystemExit(f"Replays differ from the stored runs: {bad}")


if __name__ == "__main__":
    main()
