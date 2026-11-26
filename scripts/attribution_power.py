"""Size and power of the indirect-harm gates, and the placebo dose-response diagnostic.

Parts (all by default):

- ``toy``: a saturated FIFO partition with a null event. An execution hold of ``delta`` on
  the running job that the queue waits for shifts it and every queued successor that
  finishes inside the window by exactly ``delta``, so the planted indirect harm is known.
  Detection by the 1 s floor gate and the shaken-pair gate against ``delta``.
- ``planted``: the same on real sample windows. Each event of a stored run is replaced by a
  null event (its cap never binds), so I = 0, and a hold of ``delta`` is planted at the
  event's end on each tenant's running job with the least service left, in the curtailed
  branch only. The planted I is measured, and both gates are applied: the floor from the
  null run's placebos, the shaken pairs from shakes on the planted branch and on the
  counterfactual (the planted job is never shaken).
- ``null``: the null runs' own pairs, which both gates must never gate in.
- ``size``: leave-one-placebo-out size of the floor gate on the stored runs' placebos: each
  placebo against the maximum of the others.
- ``dose``: placebo floors and spread for holds of 1 s, 1, 10 and 60 minutes and for a
  hold matched to each tenant's mean direct delay at the event, and the share of real
  pairs each floor would gate in.

Writes CSV tables to a new OUT folder.
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.config import RunConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import (
    PLACEBO_STREAM,
    SHAKE_STREAM,
    draw_pairs,
    indirect_by_tenant,
    run_attribution,
    running_jobs,
)
from fairdr.experiments.headline import label, load_folder, rebuild_inputs
from fairdr.experiments.inputs import build_policy
from fairdr.metrics.attribution import Window, projected_completion, windows
from fairdr.metrics.placebo import (
    HOLD_OFFSET_MAX_MS,
    HOLD_OFFSET_STEP_MS,
    PLACEBO_K,
    SHAKE_K,
    SHAKE_MS,
    SIGN_LEVEL,
    sign_test_p,
    tenant_tests,
)
from fairdr.metrics.stored import StoredRun
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import NodeSpec, Perturbation, PowerModelSpec
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy

MINUTE_MS = 60_000
DELTAS_MS = (1_000, 10_000, 60_000, 600_000, 3_600_000)
DOSE_HOLDS_MS = (1_000, 60_000, 600_000, 3_600_000)
NULL_TARGET_W = 10**12


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def shaken_gate(observed: int, shaken: Sequence[int]) -> tuple[bool, Fraction | None]:
    """The shaken-pair rule: gated in and the sign-test p-value (None when I = 0)."""
    if observed == 0 or not shaken:
        return False, None
    same = sum(1 for value in shaken if _sign(value) == _sign(observed))
    p_value = sign_test_p(same, len(shaken))
    smallest = next(m for m in range(1, 64) if sign_test_p(m, m) <= SIGN_LEVEL)
    return len(shaken) >= smallest and p_value <= SIGN_LEVEL, p_value


def _offsets(anchor_ms: int, end_ms: int, hold_ms: int) -> list[int]:
    last = end_ms - anchor_ms - hold_ms
    return list(range(0, min(HOLD_OFFSET_MAX_MS, last) + 1, HOLD_OFFSET_STEP_MS))


def _eligible(
    inputs: EngineInputs, snapshot: engine.Snapshot, anchor_ms: int, offsets: Sequence[int]
) -> dict[int, frozenset[int]]:
    sim = engine.fork(snapshot)
    found: dict[int, frozenset[int]] = {}
    for offset in offsets:
        engine.run_until(sim, anchor_ms + offset)
        found[offset] = running_jobs(inputs, sim)
    return found


class Shaker:
    """Shaken pairs for one event: the counterfactual side is shared by every plant."""

    def __init__(
        self,
        inputs: EngineInputs,
        window: Window,
        anchor_ms: int,
        counterfactual_end: engine.Snapshot,
        root_seed: int,
    ) -> None:
        self.inputs, self.window, self.anchor_ms = inputs, window, anchor_ms
        self.counterfactual_end, self.root_seed = counterfactual_end, root_seed
        self.offsets = _offsets(anchor_ms, window.end_ms, SHAKE_MS)
        self.counterfactual_running = _eligible(inputs, counterfactual_end, anchor_ms, self.offsets)
        self.cache: dict[tuple[tuple[int, ...], tuple[int, ...]], engine.Sim] = {}
        self.tenant_of = {job.job_id: job.tenant for job in inputs.jobs}

    def values(self, curtailed_end: engine.Snapshot, tenant: str, exclude: int) -> list[int]:
        """Tenant ``tenant``'s shaken I_k between a curtailed branch and the counterfactual."""
        running = _eligible(self.inputs, curtailed_end, self.anchor_ms, self.offsets)
        names = sorted({job.tenant for job in self.inputs.jobs}, key=lambda n: n.encode())
        pairs: dict[str, list[tuple[int, int]]] = {name: [] for name in names}
        for offset in self.offsets:
            for job_id in sorted(running[offset] & self.counterfactual_running[offset]):
                if job_id != exclude:
                    pairs[self.tenant_of[job_id]].append((job_id, offset))
        picks = {
            name: draw_pairs(
                pairs[name],
                SHAKE_K,
                root_seed=self.root_seed,
                event_id=self.window.event_id,
                tenant=name,
                stream=SHAKE_STREAM,
            )
            for name in names
        }
        values: list[int] = []
        for index in range(len(picks[tenant])):
            held = [picks[name][index] for name in names if index < len(picks[name])]
            key = (tuple(j for j, _ in held), tuple(o for _, o in held))
            perturb = Perturbation(key[0], SHAKE_MS, "execution_hold", start_offsets_ms=key[1])
            if key not in self.cache:
                self.cache[key] = engine.run_until(
                    engine.fork(self.counterfactual_end, perturb=perturb), self.window.end_ms
                )
            curtailed = engine.run_until(
                engine.fork(curtailed_end, perturb=perturb), self.window.end_ms
            )
            values.append(
                indirect_by_tenant(self.inputs, self.window, curtailed, self.cache[key])[tenant]
            )
        return values


def _null(inputs: EngineInputs) -> EngineInputs:
    return replace(
        inputs, events=tuple(replace(event, target_w=NULL_TARGET_W) for event in inputs.events)
    )


def planted_cases(
    inputs: EngineInputs,
    policy_factory: Any,
    root_seed: int,
    deltas: Sequence[int],
    run_name: str,
) -> list[dict[str, Any]]:
    """Plant holds of each ``delta`` on null events of ``inputs`` and apply both gates."""
    null = _null(inputs)
    base = run_attribution(
        null, policy_factory(), placebos=PLACEBO_K, shakes=SHAKE_K, root_seed=root_seed
    )
    plan = tuple(item.window for item in base.windows)
    floors = {
        (test.event_id, test.tenant): test
        for test in tenant_tests(null.jobs, null.tenants, plan, base.attributions, base.placebos)
    }
    null_rows = [
        {"run": run_name, "event_id": t.event_id, "tenant": t.tenant, "gated_floor": t.gated_in}
        for t in floors.values()
    ]
    null_shaken: dict[tuple[int, str], list[int]] = defaultdict(list)
    for shake in base.shakes:
        null_shaken[(shake.event_id, shake.tenant)].append(shake.indirect_gpu_ms)
    for row in null_rows:
        values = null_shaken[(row["event_id"], row["tenant"])]
        row["gated_shaken"] = shaken_gate(0, values)[0]
        row["indirect"] = floors[(row["event_id"], row["tenant"])].indirect_gpu_ms
    ends = {event.event_id: event.end_ms for event in null.events}
    specs = {job.job_id: job for job in null.jobs}
    sim = engine.create_sim(null, policy_factory())
    rows: list[dict[str, Any]] = []
    for window in windows(null.events, null.horizon_ms):
        engine.run_until(sim, window.cut_ms)
        cut = engine.snapshot(sim)
        anchor = ends[window.event_id]
        engine.run_until(sim, anchor)
        curtailed_end = engine.snapshot(sim)
        observed = {o.job_id: o for o in engine.observe_jobs(sim)}
        counterfactual = engine.run_until(engine.fork(cut, drop_event=window.event_id), anchor)
        counterfactual_end = engine.snapshot(counterfactual)
        counterfactual_t = engine.run_until(engine.fork(counterfactual_end), window.end_ms)
        shaker = Shaker(null, window, anchor, counterfactual_end, root_seed)
        running = running_jobs(null, sim)
        for tenant in sorted({job.tenant for job in null.jobs}, key=lambda n: n.encode()):
            candidates = [
                (specs[j].service_ms - observed[j].progress_ms, j)
                for j in running
                if specs[j].tenant == tenant
            ]
            if not candidates:
                continue
            _, job_id = min(candidates)
            test = floors[(window.event_id, tenant)]
            for delta in deltas:
                if anchor + delta >= window.end_ms:
                    continue
                plant = Perturbation((job_id,), delta, "execution_hold", start_offsets_ms=(0,))
                planted_end = engine.snapshot(engine.fork(curtailed_end, perturb=plant))
                planted_t = engine.run_until(engine.fork(planted_end), window.end_ms)
                indirect = indirect_by_tenant(null, window, planted_t, counterfactual_t)[tenant]
                shaken = shaker.values(planted_end, tenant, job_id)
                gated_shaken, p_value = shaken_gate(indirect, shaken)
                rows.append(
                    {
                        "run": run_name,
                        "event_id": window.event_id,
                        "tenant": tenant,
                        "held_job": job_id,
                        "held_gpus": specs[job_id].gpus,
                        "delta_ms": delta,
                        "planted_indirect": indirect,
                        "floor": test.floor_gpu_ms,
                        "placebos": test.placebo_count,
                        "gated_floor": test.testable
                        and test.floor_gpu_ms is not None
                        and abs(indirect) > test.floor_gpu_ms,
                        "shakes": len(shaken),
                        "same_sign": sum(1 for v in shaken if _sign(v) == _sign(indirect)),
                        "sign_p": p_value,
                        "gated_shaken": gated_shaken,
                    }
                )
        engine.run_until(sim, window.end_ms)
    return rows + [dict(row, kind="null") for row in null_rows]


def toy_inputs() -> EngineInputs:
    """One tenant, two 8-GPU nodes: J0 and J1 run, J2 to J4 queue behind J1, null event."""
    power = PowerModelSpec(
        gpu_tdp_w=300,
        bare_idle_w=30,
        allocated_idle_w=30,
        host_w=0,
        waking_node_w=0,
        wake_ms=0,
        drain_empty_nodes=False,
    )
    services = {0: 900, 1: 600, 2: 60, 3: 60, 4: 60}
    jobs = tuple(
        JobSpec(
            job_id=job_id,
            tenant="A",
            user="u",
            submit_ms=0,
            service_ms=minutes * MINUTE_MS,
            predicted_service_ms=minutes * MINUTE_MS,
            gpus=8,
            nodes=1,
            ckpt_interval_ms=None,
            ckpt_stall_ms=0,
            restore_ms=0,
            active_power_frac_permille=800,
            priority_tier=0,
        )
        for job_id, minutes in services.items()
    )
    return EngineInputs(
        jobs=jobs,
        tenants=(TenantSpec("A", 16, (0, 1)),),
        nodes=(NodeSpec(0, "A", 8), NodeSpec(1, "A", 8)),
        power=power,
        events=(CurtailmentEvent(1, 50 * MINUTE_MS, 60 * MINUTE_MS, 120 * MINUTE_MS, 10**9),),
        resume_ramp_ms=0,
        horizon_ms=1_500 * MINUTE_MS,
    )


def toy_rows(deltas: Sequence[int]) -> list[dict[str, Any]]:
    """Planted holds on J1 in the toy; the hand value is 4 jobs x 8 GPUs x delta."""
    inputs = toy_inputs()

    def factory() -> CurtailmentPolicy[Any]:
        from fairdr.config import FairDRConfig

        return ThroughputGreedy(FairDRConfig())

    rows = planted_cases(inputs, factory, 0, deltas, "toy")
    return [row for row in rows if row.get("kind") != "null" and row["held_job"] == 1]


def size_rows(runs: Sequence[StoredRun]) -> list[dict[str, Any]]:
    """Leave-one-placebo-out: each placebo's |Pi| against the maximum of the others."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        if run.attribution is None:
            continue
        by_pair: dict[tuple[int, str], list[int]] = defaultdict(list)
        for placebo in run.attribution.placebos:
            by_pair[(placebo.event_id, placebo.tenant)].append(abs(placebo.statistic_gpu_ms))
        for (event_id, tenant), values in by_pair.items():
            if len(values) < PLACEBO_K:
                continue
            rejected = sum(
                1
                for index, value in enumerate(values)
                if value > max(values[:index] + values[index + 1 :])
            )
            rows.append(
                {
                    "run": label(run),
                    "seed": run.root_seed,
                    "event_id": event_id,
                    "tenant": tenant,
                    "placebos": len(values),
                    "rejected": rejected,
                }
            )
    return rows


def dose_rows(
    inputs: EngineInputs, policy_factory: Any, root_seed: int, run_name: str
) -> list[dict[str, Any]]:
    """Floors for fixed hold lengths and for holds matched to each tenant's direct dose."""
    rows: list[dict[str, Any]] = []
    specs = {job.job_id: job for job in inputs.jobs}
    observed: dict[tuple[int, str], int] = {}
    matched: dict[tuple[int, str], int] = {}
    for hold in DOSE_HOLDS_MS:
        result = run_attribution(
            inputs, policy_factory(), placebos=PLACEBO_K, root_seed=root_seed, placebo_hold_ms=hold
        )
        if not observed:
            for record in result.attributions:
                key = (record.event_id, record.tenant)
                observed[key] = (
                    observed.get(key, 0) + specs[record.job_id].gpus * record.indirect_ms
                )
            direct: dict[tuple[int, str], list[int]] = defaultdict(list)
            for record in result.attributions:
                if record.direct_ms > 0:
                    direct[(record.event_id, record.tenant)].append(record.direct_ms)
            matched = {key: max(1_000, round(statistics.mean(v))) for key, v in direct.items()}
        by_pair: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)
        for placebo in result.placebos:
            by_pair[(placebo.event_id, placebo.tenant)].append(
                (placebo.statistic_gpu_ms, specs[placebo.held_job_id].gpus)
            )
        for key, values in by_pair.items():
            rows.append(_dose_row(run_name, key, f"{hold // 1000} s", hold, values, observed[key]))
    # Dose-matched: each tenant held alone, for its own mean direct delay at the event.
    sim = engine.create_sim(inputs, policy_factory())
    for window in windows(inputs.events, inputs.horizon_ms):
        engine.run_until(sim, window.cut_ms)
        cut = engine.snapshot(sim)
        base_sim = engine.fork(cut, drop_event=window.event_id)
        pairs: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for offset in _offsets(window.cut_ms, window.end_ms, 1_000):
            engine.run_until(base_sim, window.cut_ms + offset)
            for job_id in running_jobs(inputs, base_sim):
                pairs[specs[job_id].tenant].append((job_id, offset))
        engine.run_until(base_sim, window.end_ms)
        base = {
            o.job_id: projected_completion(specs[o.job_id], o, window.end_ms)
            for o in engine.observe_jobs(base_sim)
            if specs[o.job_id].submit_ms < window.end_ms
        }
        for tenant, found in sorted(pairs.items()):
            hold = matched.get((window.event_id, tenant))
            if hold is None:
                continue
            usable = [(j, o) for j, o in found if window.cut_ms + o + hold <= window.end_ms]
            picks = draw_pairs(
                usable,
                PLACEBO_K,
                root_seed=root_seed,
                event_id=window.event_id,
                tenant=tenant,
                stream=PLACEBO_STREAM,
            )
            values: list[tuple[int, int]] = []
            for job_id, offset in picks:
                perturb = Perturbation(
                    (job_id,), hold, "execution_hold", start_offsets_ms=(offset,)
                )
                branch = engine.run_until(
                    engine.fork(cut, drop_event=window.event_id, perturb=perturb), window.end_ms
                )
                lag = 0
                for o in engine.observe_jobs(branch):
                    job = specs[o.job_id]
                    if job.tenant == tenant and job.submit_ms < window.end_ms:
                        lag += job.gpus * (
                            projected_completion(job, o, window.end_ms) - base[o.job_id]
                        )
                values.append((lag - specs[job_id].gpus * hold, specs[job_id].gpus))
            key = (window.event_id, tenant)
            rows.append(_dose_row(run_name, key, "matched", hold, values, observed.get(key, 0)))
        engine.run_until(sim, window.end_ms)
    return rows


def _dose_row(
    run_name: str, key: tuple[int, str], name: str, hold: int, values: list[tuple[int, int]], i: int
) -> dict[str, Any]:
    floor = max((abs(v) for v, _ in values), default=None)
    spread = [abs(v) / (g * hold / 1_000) for v, g in values]
    return {
        "run": run_name,
        "event_id": key[0],
        "tenant": key[1],
        "hold": name,
        "hold_ms": hold,
        "placebos": len(values),
        "floor": floor,
        "zeros": sum(1 for v, _ in values if v == 0),
        "max_spread_per_gpu_s": max(spread, default=None),
        "indirect": i,
        "gated": len(values) >= PLACEBO_K and floor is not None and abs(i) > floor and i != 0,
    }


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if row.get(k) is None else row.get(k) for k in columns})


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Stored runs with attribution exports")
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--labels", default="throughput-greedy")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--dose-seeds", default="0")
    parser.add_argument("--parts", default="toy,planted,size,dose")
    args = parser.parse_args(argv)
    parts = set(args.parts.split(","))
    args.out.mkdir(parents=True, exist_ok=False)
    stored = load_folder(args.runs)
    labels = set(args.labels.split(","))
    seeds = {int(s) for s in args.seeds.split(",")}
    dose_seeds = {int(s) for s in args.dose_seeds.split(",")}
    if "toy" in parts:
        _write(args.out / "toy.csv", toy_rows((500, *DELTAS_MS)))
        print("toy done", flush=True)
    if "size" in parts:
        _write(args.out / "size.csv", size_rows(stored))
        print("size done", flush=True)
    planted: list[dict[str, Any]] = []
    dose: list[dict[str, Any]] = []
    for run in sorted(stored, key=lambda r: (label(r), r.root_seed)):
        if label(run) not in labels or run.attribution is None:
            continue
        config = RunConfig.model_validate(run.configuration)
        inputs = rebuild_inputs(run, args.data_root)

        def factory(config: RunConfig = config, inputs: EngineInputs = inputs) -> Any:
            return build_policy(config, inputs.tenants, config.root_seed, inputs.events)

        name = f"{label(run)} seed {run.root_seed}"
        if "planted" in parts and run.root_seed in seeds:
            planted.extend(planted_cases(inputs, factory, config.root_seed, DELTAS_MS, name))
            print(f"planted {name} done", flush=True)
        if "dose" in parts and run.root_seed in dose_seeds:
            dose.extend(dose_rows(inputs, factory, config.root_seed, name))
            print(f"dose {name} done", flush=True)
    _write(args.out / "planted.csv", [r for r in planted if r.get("kind") != "null"])
    _write(args.out / "null.csv", [r for r in planted if r.get("kind") == "null"])
    _write(args.out / "dose.csv", dose)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.set_int_max_str_digits(0)
    main()
