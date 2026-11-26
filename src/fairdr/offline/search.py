"""R1: exact search over notice-time pause sets, in hindsight, on small instances.

The search walks the events in notice order. At each notice it snapshots the run, forks the
counterfactual once (event dropped, run to ``T_e``) and then one child per option of
``ScriptedPolicy``: each irredundant feasible pause set and, by default, each one-job
superset and each set held to the event's end; every other decision is
throughput-greedy's. Each leaf runs to the horizon and is scored with the ungated forked
attribution ``Ddir + R + I`` of every event and, for comparison with R2, with the global
delay against the zero-event reference. The optimum is the lexicographic min-max of the
tenant slowdowns ``x_u``.

States reached twice with the same engine digest are expanded once. The digest chains
the whole record history, so this merges only runs that are identical so far, which is
always sound but rarely fires. Only the Pareto front of the leaves' tenant vectors is
kept, with the optimum always on it.

Limits are explicit (``SearchLimits``): too many events, jobs, candidates per notice,
options per notice or leaves raise ``InstanceTooLargeError`` instead of truncating.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from time import perf_counter_ns
from typing import Any, cast

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.attribution import (
    Window,
    direct_time_ms,
    event_attribution,
    residual_ms,
    windows,
)
from fairdr.metrics.core import TAU_MS, WINDOW_MS, all_charges, exposure_set, global_delay
from fairdr.model.records import DirectCharge, JobObservation
from fairdr.offline.objective import (
    TenantValues,
    dominates,
    ranking_key,
    tenant_slowdowns,
    ungated_delay_ms,
)
from fairdr.offline.scripted import (
    InstanceTooLargeError,
    ScriptedPolicy,
    ScriptState,
    with_choice,
)
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy


@dataclass(frozen=True, slots=True)
class SearchLimits:
    """The largest instance the exact search accepts; exceeding one raises.

    The defaults follow the planned envelope: up to 3 events, about 100 jobs and 10 to 12
    candidates per notice. ``max_leaves`` bounds the leaves visited; the search refuses
    at once when the option counts along its first path already multiply past it.
    """

    max_events: int = 3
    max_jobs: int = 150
    max_candidates: int = 12
    max_options: int = 512
    max_leaves: int = 50_000


@dataclass(frozen=True, slots=True)
class Leaf:
    """One complete scripted run.

    ``plan`` holds, per event in notice order, its ID, the paused job IDs and whether
    they were held to the event's end; ``choices`` holds the option indices behind them.
    ``forked`` is ``x_u`` from the ungated per-event sum, ``global_values`` from the global
    delay. ``valid`` is false if the cap was violated.
    """

    plan: tuple[tuple[int, tuple[int, ...], bool], ...]
    choices: tuple[int, ...]
    forked: TenantValues
    global_values: TenantValues
    valid: bool


@dataclass(frozen=True, slots=True)
class SearchResult:
    """The optimum under each delay, the Pareto fronts and what the search visited.

    ``best_forked`` and ``best_global`` are None only when no leaf is valid.
    ``options`` maps each event ID to the most options any of its notices offered.
    """

    window_ms: int | None
    tau_ms: int
    supersets: bool
    holds: bool
    best_forked: Leaf | None
    best_global: Leaf | None
    forked_front: tuple[Leaf, ...]
    global_front: tuple[Leaf, ...]
    leaves: int
    invalid_leaves: int
    merged_states: int
    options: tuple[tuple[int, int], ...]
    wall_time_ns: int


@dataclass(frozen=True, slots=True)
class _Cut:
    window: Window
    curtailed: tuple[JobObservation, ...]
    counterfactual: tuple[JobObservation, ...]
    carried: tuple[DirectCharge, ...]


@dataclass(slots=True)
class _Search:
    inputs: EngineInputs
    plan: tuple[Window, ...]
    reference: tuple[JobObservation, ...]
    exposure: frozenset[int]
    tau_ms: int
    limits: SearchLimits
    best_forked: Leaf | None = None
    best_global: Leaf | None = None
    forked_front: list[Leaf] = field(default_factory=list)
    global_front: list[Leaf] = field(default_factory=list)
    leaves: int = 0
    invalid: int = 0
    merged: int = 0
    seen: set[tuple[int, bytes]] = field(default_factory=set)
    options: dict[int, int] = field(default_factory=dict)
    estimate: int = 1


def check_limits(inputs: EngineInputs, limits: SearchLimits) -> None:
    """Reject an instance whose size alone exceeds the limits."""
    if len(inputs.events) > limits.max_events:
        raise InstanceTooLargeError(
            f"{len(inputs.events)} events; the exact search accepts at most {limits.max_events}"
        )
    if len(inputs.jobs) > limits.max_jobs:
        raise InstanceTooLargeError(
            f"{len(inputs.jobs)} jobs; the exact search accepts at most {limits.max_jobs}"
        )


def reference_observations(inputs: EngineInputs) -> tuple[JobObservation, ...]:
    """The zero-event reference run at ``H``: same inputs, empty calendar."""
    sim = engine.create_sim(replace(inputs, events=()), ThroughputGreedy(FairDRConfig()))
    engine.run_until(sim, inputs.horizon_ms)
    return engine.observe_jobs(sim)


def window_charges(charges: Sequence[DirectCharge], window: Window) -> tuple[DirectCharge, ...]:
    """The charges with ledger time inside the window, as the attribution runner keeps."""
    return tuple(
        charge
        for charge in charges
        if (
            window.cut_ms <= charge.interval_start_ms < window.end_ms
            if charge.kind == "rollback"
            else charge.interval_start_ms < window.end_ms and charge.interval_end_ms > window.cut_ms
        )
    )


def _keep_front(front: list[Leaf], leaf: Leaf, of: Callable[[Leaf], TenantValues]) -> None:
    """Add ``leaf`` unless an equal or dominating vector is kept; drop what it dominates."""
    values = of(leaf)
    if any(of(item) == values or dominates(of(item), values) for item in front):
        return
    front[:] = [item for item in front if not dominates(values, of(item))]
    front.append(leaf)


def _forked(leaf: Leaf) -> TenantValues:
    return leaf.forked


def _global(leaf: Leaf) -> TenantValues:
    return leaf.global_values


type _Plan = tuple[tuple[int, tuple[int, ...], bool], ...]


def _score(
    state: _Search, sim: engine.Sim, cuts: tuple[_Cut, ...], plan: _Plan, choices: tuple[int, ...]
) -> None:
    inputs = state.inputs
    engine.run_until(sim, inputs.horizon_ms)
    log = engine.records(sim)
    observations = engine.observe_jobs(sim)
    charges = all_charges(log, observations)
    carried = {cut.window.event_id: cut.carried for cut in cuts}
    rows = []
    for cut in cuts:
        window = cut.window
        rows.extend(
            event_attribution(
                inputs.jobs,
                window,
                cut.curtailed,
                cut.counterfactual,
                direct_time_ms(charges, cut.carried, window.cut_ms, window.end_ms),
                residual_ms(charges, window.event_id, state.plan, carried, inputs.horizon_ms),
            )
        )
    leaf = Leaf(
        plan,
        choices,
        tenant_slowdowns(
            inputs.jobs, inputs.tenants, state.exposure, ungated_delay_ms(rows), tau_ms=state.tau_ms
        ),
        tenant_slowdowns(
            inputs.jobs,
            inputs.tenants,
            state.exposure,
            global_delay(state.reference, observations, inputs.horizon_ms),
            tau_ms=state.tau_ms,
        ),
        not log.violations,
    )
    state.leaves += 1
    if not leaf.valid:
        state.invalid += 1
        return
    if state.best_forked is None or ranking_key(leaf.forked) < ranking_key(
        state.best_forked.forked
    ):
        state.best_forked = leaf
    if state.best_global is None or ranking_key(leaf.global_values) < ranking_key(
        state.best_global.global_values
    ):
        state.best_global = leaf
    _keep_front(state.forked_front, leaf, _forked)
    _keep_front(state.global_front, leaf, _global)


def _expand(
    state: _Search,
    sim: engine.Sim,
    depth: int,
    cuts: tuple[_Cut, ...],
    plan: _Plan,
    choices: tuple[int, ...],
) -> None:
    if depth == len(state.plan):
        if state.leaves >= state.limits.max_leaves:
            raise InstanceTooLargeError(
                f"More than {state.limits.max_leaves} leaves; raise the limit or shrink"
                " the instance"
            )
        _score(state, sim, cuts, plan, choices)
        return
    window = state.plan[depth]
    engine.run_until(sim, window.cut_ms)
    key = (depth, engine.digest(sim))
    if key in state.seen:
        state.merged += 1
        return
    state.seen.add(key)
    snap = engine.snapshot(sim)
    counterfactual = engine.fork(snap, drop_event=window.event_id)
    engine.run_until(counterfactual, window.end_ms)
    observed = engine.observe_jobs(counterfactual)
    carried = window_charges(all_charges(engine.records(counterfactual), observed), window)
    count: int | None = None
    index = 0
    while count is None or index < count:
        child = engine.fork(snap)
        child.policy_state = with_choice(
            cast(ScriptState, child.policy_state), window.event_id, index
        )
        engine.run_until(child, window.end_ms)
        script = cast(ScriptState, child.policy_state)
        if count is None:
            count = script.options
            if count > state.limits.max_options:
                raise InstanceTooLargeError(
                    f"Event {window.event_id} offers {count} pause sets; the limit is"
                    f" {state.limits.max_options}"
                )
            if window.event_id not in state.options:
                state.estimate *= count
                if state.estimate > state.limits.max_leaves:
                    raise InstanceTooLargeError(
                        f"The first path alone implies {state.estimate} leaves; the limit is"
                        f" {state.limits.max_leaves}"
                    )
            state.options[window.event_id] = max(state.options.get(window.event_id, 0), count)
        cut = _Cut(window, engine.observe_jobs(child), observed, carried)
        _expand(
            state,
            child,
            depth + 1,
            (*cuts, cut),
            (*plan, (window.event_id, script.chosen, script.held)),
            (*choices, index),
        )
        index += 1


def search(
    inputs: EngineInputs,
    *,
    window_ms: int | None = WINDOW_MS,
    tau_ms: int = TAU_MS,
    supersets: bool = True,
    holds: bool = True,
    limits: SearchLimits | None = None,
    config: FairDRConfig | None = None,
) -> SearchResult:
    """R1 on one instance. ``config`` is throughput-greedy's, which decides headroom."""
    limits = limits if limits is not None else SearchLimits()
    check_limits(inputs, limits)
    started = perf_counter_ns()
    plan = windows(inputs.events, inputs.horizon_ms, window_ms)
    reference = reference_observations(inputs)
    state = _Search(
        inputs,
        plan,
        reference,
        exposure_set(inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=window_ms),
        tau_ms,
        limits,
    )
    policy = ScriptedPolicy(
        ThroughputGreedy(config if config is not None else FairDRConfig()),
        supersets=supersets,
        holds=holds,
        max_candidates=limits.max_candidates,
    )
    _expand(state, engine.create_sim(inputs, policy), 0, (), (), ())
    return SearchResult(
        window_ms,
        tau_ms,
        supersets,
        holds,
        state.best_forked,
        state.best_global,
        tuple(state.forked_front),
        tuple(state.global_front),
        state.leaves,
        state.invalid,
        state.merged,
        tuple(sorted(state.options.items())),
        perf_counter_ns() - started,
    )


@dataclass(frozen=True, slots=True)
class PolicyOutcome:
    """One online policy's tenant slowdowns under both delays, for comparison with R1."""

    name: str
    forked: TenantValues
    global_values: TenantValues
    valid: bool


def evaluate_policy(
    inputs: EngineInputs,
    policy: CurtailmentPolicy[Any],
    *,
    window_ms: int | None = WINDOW_MS,
    tau_ms: int = TAU_MS,
    reference: Sequence[JobObservation] | None = None,
) -> PolicyOutcome:
    """Run ``policy`` with forked attribution and score it as R1 scores a leaf."""
    result = run_attribution(inputs, policy, window_ms=window_ms)
    reference = reference if reference is not None else reference_observations(inputs)
    exposure = exposure_set(
        inputs.jobs, reference, inputs.events, inputs.horizon_ms, window_ms=window_ms
    )
    return PolicyOutcome(
        policy.name,
        tenant_slowdowns(
            inputs.jobs,
            inputs.tenants,
            exposure,
            ungated_delay_ms(result.attributions),
            tau_ms=tau_ms,
        ),
        tenant_slowdowns(
            inputs.jobs,
            inputs.tenants,
            exposure,
            global_delay(reference, result.observations, inputs.horizon_ms),
            tau_ms=tau_ms,
        ),
        not result.records.violations,
    )
