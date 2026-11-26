"""Reprieve's large-eta limit on a sample: decision agreement with least-debt-first (LEX),
debt and its spread, gated M1 and M2, and the single-event spread bound by charge kind.

For each seed, Reprieve at every eta, LEX and the water-filling selector run with the
seed's calendar. A shadow pass replays each run and asks LEX for its actions on the same
view and ledger at every callback; a second pass runs forked attribution with placebos and
shaken pairs for the gated metrics. Writes runs.csv and summary.md to a new OUT folder.
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

from fairdr.config import RunConfig, load_config
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.experiments.sweep import load_calendar
from fairdr.metrics.core import all_charges, quota_capped_burden
from fairdr.metrics.forked import ForkedMetricsCalculator
from fairdr.metrics.placebo import PLACEBO_K
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobObservation
from fairdr.policies.api import Action, CancelPause, ClusterView, CurtailmentPolicy, Pause
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.policies.limits import LeastDebtFirst, WaterFilling
from fairdr.workload.adapter import HeliosSliceAdapter

sys.set_int_max_str_digits(0)

ETAS = ("0", "1", "4", "16", "64", "256", "1024")
PROBE_ETAS = (0, *(2**power for power in range(17)))
"""The eta grid on which LEX runs locate, per decision, where Reprieve starts to agree."""
KIND_SETS = {
    "all": ("pause", "signal_checkpoint", "restore", "rollback", "defer"),
    "pause kinds": ("pause", "signal_checkpoint", "restore", "rollback"),
    "defer": ("defer",),
}
MINUTE_MS = 60_000


def policy_label(policy: str) -> str:
    return f"reprieve eta={policy}" if policy in ETAS else policy


def configured(base: RunConfig, seed: int, policy: str) -> RunConfig:
    raw = base.model_dump()
    raw["root_seed"] = seed
    raw["power"]["drain_empty_nodes"] = True
    raw["policy"]["name"] = "fairdr"
    if policy in ETAS:
        raw["policy"]["scoring"]["eta"] = policy
    return RunConfig.model_validate(raw)


def make_policy(config: RunConfig, policy: str) -> CurtailmentPolicy[FairDRState]:
    scoring = config.policy.scoring
    if policy == "least-debt-first":
        return LeastDebtFirst(scoring)
    if policy == "water-filling":
        return WaterFilling(scoring)
    return FairDR(scoring)


def _decides(actions: Sequence[Action]) -> bool:
    return any(isinstance(action, Pause | CancelPause) for action in actions)


@dataclass
class Shadow:
    """Delegates to ``policy``; at each callback also asks LEX and counts agreement."""

    policy: CurtailmentPolicy[FairDRState]
    lex: LeastDebtFirst
    probe: bool = False
    thresholds: list[int] = field(default_factory=list[int])
    counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(
            ("callbacks", "agree", "decisions", "agree_decisions", "signals", "agree_signals"),
            0,
        )
    )

    @property
    def name(self) -> str:
        return self.policy.name

    def init_state(self, tenants: Sequence[TenantSpec]) -> FairDRState:
        return self.policy.init_state(tenants)

    def _threshold(
        self, view: ClusterView, state: FairDRState, event: CurtailmentEvent | None
    ) -> int:
        """The least eta on PROBE_ETAS from which Reprieve takes LEX's actions at every
        larger grid value, here."""
        lex = (
            self.lex.on_signal(view, event, state)[0]
            if event is not None
            else self.lex.on_headroom(view, state)[0]
        )
        least = PROBE_ETAS[-1] + 1
        for eta in reversed(PROBE_ETAS):
            reprieve = FairDR(self.lex.config.model_copy(update={"eta": Decimal(eta)}))
            actions = (
                reprieve.on_signal(view, event, state)[0]
                if event is not None
                else reprieve.on_headroom(view, state)[0]
            )
            if actions != lex:
                break
            least = eta
        return least

    def _count(self, mine: Sequence[Action], lex: Sequence[Action], signal: bool) -> None:
        same = list(mine) == list(lex)
        self.counts["callbacks"] += 1
        self.counts["agree"] += same
        if _decides(mine) or _decides(lex):
            self.counts["decisions"] += 1
            self.counts["agree_decisions"] += same
        if signal:
            self.counts["signals"] += 1
            self.counts["agree_signals"] += same

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        actions, after = self.policy.on_signal(view, event, state)
        lex = self.lex.on_signal(view, event, state)[0]
        self._count(actions, lex, True)
        if self.probe and (_decides(actions) or _decides(lex)):
            self.thresholds.append(self._threshold(view, state, event))
        return actions, after

    def on_headroom(
        self, view: ClusterView, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        actions, after = self.policy.on_headroom(view, state)
        lex = self.lex.on_headroom(view, state)[0]
        self._count(actions, lex, False)
        if self.probe and (_decides(actions) or _decides(lex)):
            self.thresholds.append(self._threshold(view, state, None))
        return actions, after

    def on_charge(self, charge: DirectCharge, state: FairDRState) -> FairDRState:
        return self.policy.on_charge(charge, state)


def debts_min(
    charges: Sequence[DirectCharge], tenants: Sequence[TenantSpec], kinds: Sequence[str]
) -> dict[str, Fraction]:
    """Quota-capped ledger debt over the charges of ``kinds``, in minutes per quota GPU."""
    burden = quota_capped_burden((c for c in charges if c.kind in kinds), tenants)
    quotas = {tenant.tenant: tenant.quota_gpus for tenant in tenants}
    return {name: Fraction(value, quotas[name] * MINUTE_MS) for name, value in burden.items()}


def spread_checks(
    charges: Sequence[DirectCharge],
    tenants: Sequence[TenantSpec],
    events: Sequence[CurtailmentEvent],
) -> dict[str, dict[str, Any]]:
    """Per charge-kind set: the spread max D - min D after each event, the largest single
    event increment so far, and the events after which the spread exceeds it."""
    result: dict[str, dict[str, Any]] = {}
    order = [event.event_id for event in events]
    excess = dict.fromkeys(("pause kinds", "defer"), Fraction(0))
    for label, kinds in KIND_SETS.items():
        increments: list[Fraction] = []
        violations = 0
        spread = largest = Fraction(0)
        for index, event_id in enumerate(order):
            own = [c for c in charges if c.cause_event_id == event_id]
            increments.append(max(debts_min(own, tenants, kinds).values(), default=Fraction(0)))
            upto = set(order[: index + 1])
            cumulative = debts_min([c for c in charges if c.cause_event_id in upto], tenants, kinds)
            spread = max(cumulative.values()) - min(cumulative.values())
            largest = max(increments)
            violations += spread > largest
            if label == "all" and spread > largest:
                # Split the gap between the most and least indebted tenants by kind group.
                top = max(cumulative, key=lambda name: (cumulative[name], name))
                low = min(cumulative, key=lambda name: (cumulative[name], name))
                kept = [c for c in charges if c.cause_event_id in upto]
                for group in excess:
                    part = debts_min(kept, tenants, KIND_SETS[group])
                    excess[group] += part[top] - part[low]
        result[label] = {"spread": spread, "largest": largest, "violations": violations}
    result["all"]["gap_pause_kinds"] = excess["pause kinds"]
    result["all"]["gap_defer"] = excess["defer"]
    return result


def reference_observations(inputs: EngineInputs, config: RunConfig) -> tuple[JobObservation, ...]:
    reference = EngineInputs(
        inputs.jobs,
        inputs.tenants,
        inputs.nodes,
        inputs.power,
        (),
        inputs.resume_ramp_ms,
        inputs.horizon_ms,
    )
    sim = engine.create_sim(reference, FairDR(config.policy.scoring))
    engine.run_until(sim, reference.horizon_ms)
    return engine.observe_jobs(sim)


def one_run(task: tuple[str, int, str, str, int]) -> dict[str, Any]:
    config_path, seed, policy, events_path, placebos = task
    base = load_config(Path(config_path))
    config = configured(base, seed, policy)
    jobs = HeliosSliceAdapter.for_config(config).load(Path(config.workload_path), root_seed=seed)
    events = load_calendar(Path(events_path))[seed]
    inputs = build_engine_inputs(config, jobs, events)
    shadow = Shadow(
        make_policy(config, policy),
        LeastDebtFirst(config.policy.scoring),
        probe=policy == "least-debt-first",
    )
    sim = engine.create_sim(inputs, shadow)
    engine.run_until(sim, inputs.horizon_ms)
    shadow_charges = all_charges(engine.records(sim), engine.observe_jobs(sim))
    forked = run_attribution(
        inputs, make_policy(config, policy), placebos=placebos, shakes=placebos, root_seed=seed
    )
    charges = all_charges(forked.records, forked.observations)
    if sorted(map(repr, charges)) != sorted(map(repr, shadow_charges)):
        raise RuntimeError("The shadow pass and the attributed run diverged")
    metrics = ForkedMetricsCalculator(
        inputs.jobs,
        inputs.tenants,
        inputs.events,
        inputs.horizon_ms,
        window_ms=forked.window_ms,
        k=PLACEBO_K,
    ).evaluate(
        reference_observations(inputs, config),
        forked.records,
        forked.observations,
        forked.attributions,
        forked.placebos,
        forked.shakes,
    )
    debts = {
        name: Fraction(value) / MINUTE_MS for name, value in metrics.run.ledger_debt_ms.items()
    }
    checks = spread_checks(charges, inputs.tenants, inputs.events)
    row: dict[str, Any] = {
        "policy": policy_label(policy),
        "seed": seed,
        "M1": metrics.run.worst_slowdown,
        "worst_tenant": metrics.run.worst_tenant,
        "M2": metrics.run.mean_slowdown,
        "max_debt_min": max(debts.values()),
        "max_over_mean": max(debts.values()) / (sum(debts.values()) / len(debts)),
        "spread_min": max(debts.values()) - min(debts.values()),
        "cap_violations": len(forked.records.violations),
        **shadow.counts,
    }
    for label, check in checks.items():
        key = label.replace(" ", "_")
        row[f"spread_{key}"] = check["spread"]
        row[f"largest_increment_{key}"] = check["largest"]
        row[f"violations_{key}"] = check["violations"]
    row["violation_gap_from_pause_kinds"] = checks["all"]["gap_pause_kinds"]
    row["violation_gap_from_defer"] = checks["all"]["gap_defer"]
    row["eta_thresholds"] = " ".join(map(str, shadow.thresholds))
    row["events"] = len(inputs.events)
    for name, value in sorted(debts.items()):
        row[f"debt_{name}"] = value
    return row


def _fmt(value: Any) -> str:
    if isinstance(value, Fraction):
        return f"{float(value):.6g}"
    return str(value)


def summarize(rows: Sequence[dict[str, Any]], policies: Sequence[str]) -> str:
    lines = [
        "| Policy | Mean M1 | Mean M2 | Mean max debt (min/GPU) | Max over seeds | Mean max/mean "
        "| Agreement, all callbacks | Agreement, decision callbacks | Agreement, notices "
        "| Spread > largest increment (all / pause kinds / defer), event checks |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for policy in policies:
        mine = [row for row in rows if row["policy"] == policy_label(policy)]
        if not mine:
            continue
        n = len(mine)

        def mean(key: str, mine: list[dict[str, Any]] = mine, n: int = n) -> Fraction:
            return sum((Fraction(row[key]) for row in mine), Fraction(0)) / n

        def ratio(num: str, den: str, mine: list[dict[str, Any]] = mine) -> str:
            top, bottom = sum(row[num] for row in mine), sum(row[den] for row in mine)
            return f"{top}/{bottom} = {top / bottom:.3f}" if bottom else "n/a"

        checks = sum(row["events"] for row in mine)
        lines.append(
            f"| {policy_label(policy)} | {float(mean('M1')):.2f} | {float(mean('M2')):.2f} "
            f"| {float(mean('max_debt_min')):.1f} "
            f"| {float(max(row['max_debt_min'] for row in mine)):.1f} "
            f"| {float(mean('max_over_mean')):.2f} | {ratio('agree', 'callbacks')} "
            f"| {ratio('agree_decisions', 'decisions')} | {ratio('agree_signals', 'signals')} "
            f"| {sum(row['violations_all'] for row in mine)} / "
            f"{sum(row['violations_pause_kinds'] for row in mine)} / "
            f"{sum(row['violations_defer'] for row in mine)} of {checks} |"
        )
    lines += [
        "",
        "Gap between the most and least indebted tenant at each all-kind violation, split by "
        "charge kind (min per quota GPU, summed over violations):",
        "",
        "| Policy | Violations | From pause kinds | From deferral |",
        "|---|---|---|---|",
    ]
    for policy in policies:
        mine = [row for row in rows if row["policy"] == policy_label(policy)]
        if mine:
            pause = sum(
                (Fraction(row["violation_gap_from_pause_kinds"]) for row in mine), Fraction()
            )
            defer = sum((Fraction(row["violation_gap_from_defer"]) for row in mine), Fraction())
            lines.append(
                f"| {policy_label(policy)} | {sum(row['violations_all'] for row in mine)} "
                f"| {float(pause):.1f} | {float(defer):.1f} |"
            )
    thresholds = sorted(
        int(value)
        for row in rows
        if row["policy"] == "least-debt-first" and row["eta_thresholds"]
        for value in row["eta_thresholds"].split()
    )
    if thresholds:
        lines += [
            "",
            "Least eta on the grid 0, 1, 2, 4, ..., 65536 from which Reprieve takes LEX's actions, "
            f"per decision callback of the LEX runs ({len(thresholds)}): "
            + ", ".join(map(str, thresholds)),
        ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/scenarios/venus_top5_2day.yaml")
    parser.add_argument("--events", default="data/interim/events_venus_top5_2day.csv")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--etas", nargs="+", default=list(ETAS))
    parser.add_argument(
        "--placebos",
        type=int,
        default=PLACEBO_K,
        help="Placebo branches and shaken pairs per event",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    policies = [*args.etas, "least-debt-first", "water-filling"]
    tasks = [
        (args.config, seed, policy, args.events, args.placebos)
        for policy in policies
        for seed in args.seeds
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(one_run, tasks))
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows({key: _fmt(row.get(key, "")) for key in columns} for row in rows)
    (args.out / "summary.md").write_text(summarize(rows, policies), encoding="utf-8")
    print((args.out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
