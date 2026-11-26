"""The policies that reuse one projection per callback, and the single headroom skeleton,
take exactly the decisions of the frozen reference copies in ``tests.reference``: equal
actions and equal policy state for all seven policies, with draining, queue-aware scoring
and prediction fallback each on and off."""

from dataclasses import fields, is_dataclass, replace
from decimal import Decimal
from typing import Any

from hypothesis import event, given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.policies import baselines, common
from fairdr.policies.api import ClusterView, CompletionObservation
from fairdr.policies.fairdr import FairDR
from tests.fixtures.views import ALLOCATED, cluster_views
from tests.reference import baselines as reference_baselines
from tests.reference import common as reference_common
from tests.reference.fairdr import FairDR as ReferenceFairDR

POLICIES = (
    "fairdr",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
    "astraea-style",
    "fixed-priority",
    "round-robin-burden",
)


def plain(value: object) -> object:
    """Dataclasses as (class name, fields), so states from the two module copies compare.

    HyPPState's memory mark postdates the reference copy; under the infinite memory both
    copies run it is always None, so it is left out."""
    if is_dataclass(value) and not isinstance(value, type):
        return (
            type(value).__name__,
            tuple(
                plain(getattr(value, field.name))
                for field in fields(value)
                if not (field.name == "memory_mark" and getattr(value, field.name) is None)
            ),
        )
    if isinstance(value, tuple | list):
        return tuple(plain(entry) for entry in value)
    return value


def build(name: str, reference: bool, config: FairDRConfig, tiers: list[tuple[str, int]]) -> Any:
    module: Any = reference_baselines if reference else baselines
    if name == "fairdr":
        return (ReferenceFairDR if reference else FairDR)(config)
    if name == "fixed-priority":
        return module.FixedPriority(
            tuple(module.TenantTier(tenant, tier) for tenant, tier in tiers)
        )
    return {
        "throughput-greedy": lambda: module.ThroughputGreedy(config),
        "per-event-proportional": lambda: module.PerEventProportional(config),
        "hypp-cumulative-watts": lambda: module.HyPPCumulativeWatts(config),
        "astraea-style": lambda: module.AstraeaStyle(),
        "round-robin-burden": lambda: module.RoundRobinBurden(),
    }[name]()


def prepared_state(policy: Any, view: ClusterView, extra: dict[str, Any]) -> Any:
    """The policy's initial state with the same history applied to either copy."""
    state = policy.init_state(view.tenants)
    if policy.name == "fairdr":
        debts = extra["amounts"]
        state = replace(
            state,
            debts=tuple(
                replace(row, charged_gpu_ms=debts[index % len(debts)])
                for index, row in enumerate(state.debts)
            ),
        )
    elif policy.name == "hypp-cumulative-watts":
        amounts = extra["amounts"]
        state = replace(
            state,
            watt_time=tuple(
                replace(row, committed_w_ms=amounts[index % len(amounts)])
                for index, row in enumerate(state.watt_time)
            ),
        )
    elif policy.name == "round-robin-burden":
        state = replace(state, pointer=extra["pointer"] % len(state.tenants))
    elif policy.name == "per-event-proportional" and extra["kept"] and view.active_event:
        event_id = view.active_event.event_id
        # The reference copy's draws take only the view; the policy's also take the event,
        # whose seeded order breaks equal draws (byte order when it has none).
        draws = (
            type(policy)._draws(view)
            if isinstance(policy, reference_baselines.PerEventProportional)
            else policy._draws(view, event_id)
        )
        state = replace(state, event_id=event_id, draws=draws)
    return state


@given(
    cluster_views(max_jobs=20, max_nodes=3),
    st.sampled_from(POLICIES),
    st.booleans(),
    st.booleans(),
    st.booleans(),
    st.sampled_from(("0", "1", "2")),
    st.fixed_dictionaries(
        {
            "amounts": st.lists(st.integers(0, 10**12), min_size=1, max_size=8),
            "pointer": st.integers(0, 7),
            "kept": st.booleans(),
            "tiers": st.lists(st.integers(0, 2), min_size=8, max_size=8),
        }
    ),
)
def test_policies_match_the_reference_copies(
    value: ClusterView,
    name: str,
    drain: bool,
    queue_aware: bool,
    fallback: bool,
    eta: str,
    extra: dict[str, Any],
) -> None:
    view = replace(value, drain_empty_nodes=drain)
    if fallback:
        noisy = CompletionObservation(5000, view.tenants[0].tenant, view.now_ms, 10**6, 2 * 10**6)
        view = replace(view, new_completions=(*view.new_completions, noisy))
    config = FairDRConfig(
        eta=Decimal(eta),
        queue_aware=queue_aware,
        residual_min_samples=1,
        residual_threshold=Decimal("0.000001") if fallback else Decimal(10**9),
    )
    tiers = [(spec.tenant, tier) for spec, tier in zip(view.tenants, extra["tiers"], strict=False)]
    new = build(name, False, config, tiers)
    old = build(name, True, config, tiers)
    new_state = prepared_state(new, view, extra)
    old_state = prepared_state(old, view, extra)
    assert plain(new_state) == plain(old_state)
    kinds: set[str] = set()
    notice = view.active_event
    if notice is not None and view.now_ms < notice.start_ms:
        new_actions, after_new = new.on_signal(view, notice, new_state)
        old_actions, after_old = old.on_signal(view, notice, old_state)
        assert new_actions == old_actions
        assert plain(after_new) == plain(after_old)
        kinds.update(f"signal {type(action).__name__}" for action in new_actions)
    new_actions, after_new = new.on_headroom(view, new_state)
    old_actions, after_old = old.on_headroom(view, old_state)
    assert new_actions == old_actions
    assert plain(after_new) == plain(after_old)
    kinds.update(f"headroom {type(action).__name__}" for action in new_actions)
    for kind in sorted(kinds):
        event(kind)


@given(cluster_views(max_jobs=20, max_nodes=3), st.booleans(), st.data())
def test_projection_methods_match_the_reference_functions(
    value: ClusterView, drain: bool, data: st.DataObject
) -> None:
    view = replace(value, drain_empty_nodes=drain)
    deadline = (
        view.now_ms if view.active_event is None else max(view.now_ms, view.active_event.start_ms)
    )
    live = [job.job_id for job in view.jobs]
    allocated = [job.job_id for job in view.jobs if job.state in ALLOCATED]
    selection = data.draw(st.lists(st.sampled_from(live), unique=True) if live else st.just([]))
    excluded = [plan.job_id for plan in view.pause_plans if data.draw(st.booleans())]
    projection = common.ReservedProjection(view, deadline)
    expected = reference_common.projected_reserved_w(
        view, selection, deadline_ms=deadline, exclude_plan_job_ids=excluded
    )
    assert projection.projected(selection, excluded) == expected
    assert (
        common.projected_reserved_w(
            view, selection, deadline_ms=deadline, exclude_plan_job_ids=excluded
        )
        == expected
    )
    selected = projection.selected(selection, excluded)
    reliefs = projection.reliefs(selected, live)
    for job_id, relief in zip(live, reliefs, strict=True):
        reference = reference_common.marginal_relief_w(
            view, selection, job_id, deadline_ms=deadline, exclude_plan_job_ids=excluded
        )
        assert relief == reference == projection.relief(selection, job_id, excluded)
    target = data.draw(st.integers(0, max(view.reserved_power_w, 1)))
    victims = data.draw(
        st.lists(st.sampled_from(allocated), unique=True) if allocated else st.just([])
    )
    assert common.prune(
        view, victims, target_w=target, deadline_ms=deadline, projection=projection
    ) == reference_common.prune(view, victims, target_w=target, deadline_ms=deadline)
