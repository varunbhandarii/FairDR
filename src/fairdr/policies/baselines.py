"""Baseline curtailment policies. Each satisfies CurtailmentPolicy[State], and each state
carries the run's tenant table so that charges are validated as FairDR validates them.
Greedy-rank baselines call fairdr.policies.common, never a copy of it."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Context, Decimal, localcontext
from fractions import Fraction
from typing import Literal

from fairdr.config import FairDRConfig
from fairdr.metrics.fairshare import ideal_finish_ms
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobState
from fairdr.policies import common
from fairdr.policies.api import (
    Action,
    ClusterView,
    CompletionObservation,
    JobView,
    Pause,
)

_CHARGE_KINDS = ("pause", "defer", "signal_checkpoint", "restore", "rollback")
_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))


@dataclass(frozen=True, slots=True)
class TenantQuota:
    """One row of the run's tenant table, which every baseline state carries so that a
    charge naming an unknown tenant or exceeding its quota fails under every policy."""

    tenant: str
    quota_gpus: int


@dataclass(frozen=True, slots=True)
class GreedyState:
    """Tenant table, charge cursor and the shared prediction-residual window."""

    tenants: tuple[TenantQuota, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool


@dataclass(frozen=True, slots=True)
class TenantDraw:
    """A tenant's running-power reservation over its candidates at an event's notice."""

    tenant: str
    draw_w: int


@dataclass(frozen=True, slots=True)
class ProportionalState:
    """GreedyState's fields plus the current event's split: the tenants with positive draw
    at its notice, in shedding order. The split is kept for that event only."""

    tenants: tuple[TenantQuota, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool
    event_id: int | None
    draws: tuple[TenantDraw, ...]


@dataclass(frozen=True, slots=True)
class TenantWattTime:
    tenant: str
    quota_gpus: int
    committed_w_ms: int


@dataclass(frozen=True, slots=True)
class HyPPState:
    """Committed watt-time per tenant, which doubles as the tenant table.

    ``memory_mark`` records where the commitments were last carried forward under a
    finite memory horizon: the event ID for no memory, the day index for a daily reset,
    the time in ms for exponential decay. It stays None under infinite memory."""

    watt_time: tuple[TenantWattTime, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool
    memory_mark: int | None = None


@dataclass(frozen=True, slots=True)
class ChargeCursorState:
    tenants: tuple[TenantQuota, ...]
    last_charge_record_id: int | None


@dataclass(frozen=True, slots=True)
class RoundRobinState:
    pointer: int
    tenants: tuple[TenantQuota, ...]
    last_charge_record_id: int | None


@dataclass(frozen=True, slots=True)
class TenantTier:
    tenant: str
    tier: int


@dataclass(frozen=True, slots=True)
class EventOrder:
    """One event's seeded tenant order, materialized before time zero from the stream
    ``baseline.event_tenant_order``. Among tenants a baseline otherwise ranks equal, the
    earlier one in ``tenants`` goes first."""

    event_id: int
    tenants: tuple[str, ...]


def _validate_event_orders(orders: Sequence[EventOrder]) -> None:
    """Event IDs listed once each in increasing order; each order names a tenant once."""
    ids = [order.event_id for order in orders]
    for event_id in ids:
        common._require_int("event_id", event_id)
    if any(left >= right for left, right in zip(ids, ids[1:], strict=False)):
        raise ValueError("Event orders must list each event once, in increasing event ID")
    for order in orders:
        if not all(isinstance(name, str) for name in order.tenants):
            raise ValueError("An event order lists tenant names")
        if len(set(order.tenants)) != len(order.tenants):
            raise ValueError("An event order lists each tenant once")


def _check_event_orders(orders: Sequence[EventOrder], table: Sequence[TenantQuota]) -> None:
    """Every event order is a permutation of the run's tenants."""
    names = sorted(row.tenant for row in table)
    for order in orders:
        if sorted(order.tenants) != names:
            raise ValueError(f"Event {order.event_id}'s order must list every tenant once")


def _tie_rank(
    orders: Sequence[EventOrder] | None, event_id: int
) -> Callable[[str], tuple[int, bytes]]:
    """The tie key among tenants for one event: the seeded order when the policy has one,
    else tenant UTF-8 bytes."""
    if orders is None:
        return lambda tenant: (0, tenant.encode("utf-8"))
    order = next((entry for entry in orders if entry.event_id == event_id), None)
    if order is None:
        raise ValueError(f"No seeded tenant order for event {event_id}")
    position = {tenant: index for index, tenant in enumerate(order.tenants)}
    return lambda tenant: (position[tenant], tenant.encode("utf-8"))


def _tenant_table(tenants: Sequence[TenantSpec]) -> tuple[TenantQuota, ...]:
    """The run's tenants sorted by UTF-8 bytes; rejects the lists FairDR's init_state rejects."""
    if not tenants or len({tenant.tenant for tenant in tenants}) != len(tenants):
        raise ValueError("Tenants must be nonempty and unique")
    for tenant in tenants:
        common._require_int("quota_gpus", tenant.quota_gpus, minimum=1)
    return tuple(
        TenantQuota(tenant.tenant, tenant.quota_gpus)
        for tenant in sorted(tenants, key=lambda tenant: tenant.tenant.encode("utf-8"))
    )


def _quotas(table: Sequence[TenantQuota] | Sequence[TenantWattTime]) -> dict[str, int]:
    return {entry.tenant: entry.quota_gpus for entry in table}


def _charge_cursor(
    charge: DirectCharge, last_record_id: int | None, quotas: Mapping[str, int]
) -> int:
    """Validate a charge record exactly as FairDR does before touching state, including its
    tenant's membership and quota; return its record ID."""
    for name in (
        "record_id",
        "cause_event_id",
        "job_id",
        "interval_start_ms",
        "interval_end_ms",
        "duration_ms",
        "gpu_ms",
    ):
        common._require_int(name, getattr(charge, name))
    common._require_int("gpus", charge.gpus, minimum=1)
    if last_record_id is not None and charge.record_id <= last_record_id:
        raise ValueError("Charge record IDs must increase strictly")
    if charge.kind not in _CHARGE_KINDS:
        raise ValueError("Unknown charge kind")
    if charge.gpu_ms != charge.gpus * charge.duration_ms:
        raise ValueError("Charge GPU-time does not match duration and gang size")
    if not isinstance(charge.tenant, str) or charge.tenant not in quotas:
        raise ValueError("Charge names an unknown tenant")
    if charge.gpus > quotas[charge.tenant]:
        raise ValueError("A charged job exceeds its tenant quota")
    if charge.kind == "rollback":
        if charge.interval_start_ms != charge.interval_end_ms:
            raise ValueError("Rollback is an instantaneous lost-work charge")
    elif charge.interval_end_ms - charge.interval_start_ms != charge.duration_ms:
        raise ValueError("Slot-time charge must equal its interval duration")
    return charge.record_id


def _observe[S: (GreedyState, ProportionalState, HyPPState)](
    view: ClusterView, state: S, config: FairDRConfig
) -> S:
    """Fold the view's new completions into the window and recompute the fallback flag."""
    completions = common.update_observations(
        state.completions, view.new_completions, size=config.residual_window
    )
    return replace(
        state,
        completions=completions,
        prediction_fallback=common.prediction_fallback(completions, config),
    )


def _unit_weights(view: ClusterView) -> dict[str, Decimal]:
    return {tenant.tenant: Decimal(1) for tenant in view.tenants}


def _candidates(view: ClusterView) -> tuple[int, ...]:
    """Allocated jobs without a pending pause plan, in view order."""
    planned = {plan.job_id for plan in view.pause_plans}
    return tuple(
        job.job_id for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
    )


def _greedy_pick(
    view: ClusterView,
    projection: common.ReservedProjection,
    selection: Sequence[int],
    pool: Sequence[int],
    deadline_ms: int,
    *,
    config: FairDRConfig,
    fallback: bool,
) -> int | None:
    """The greedy-rank maximum over ``pool`` given ``selection``, from the shared greedy loop
    itself (common.greedy_pick), at unit weights. None when no job in the pool frees
    anything. ``projection`` is ``view``'s at ``deadline_ms``, built once per callback."""
    return common.greedy_pick(
        view,
        projection,
        selection,
        pool,
        deadline_ms=deadline_ms,
        weights=_unit_weights(view),
        config=config,
        fallback=fallback,
    )


def _positive(
    projection: common.ReservedProjection, selection: Sequence[int], pool: Sequence[int]
) -> list[tuple[int, int]]:
    """``(job_id, marginal relief)`` for the jobs of ``pool`` that free something on top of
    ``selection``, in pool order."""
    if not pool:
        return []
    reliefs = projection.reliefs(projection.selected(selection), pool)
    return [(job_id, relief) for job_id, relief in zip(pool, reliefs, strict=True) if relief > 0]


def _default_resume_order(view: ClusterView, held: frozenset[int] = frozenset()) -> tuple[int, ...]:
    """Eligible PAUSED jobs (no pending plan, not held) by (state_enter_ms, tenant bytes,
    job_id)."""
    planned = {plan.job_id for plan in view.pause_plans}
    eligible = [
        job
        for job in view.jobs
        if job.state is JobState.PAUSED and job.job_id not in planned and job.job_id not in held
    ]
    eligible.sort(key=lambda job: (job.state_enter_ms, job.tenant.encode("utf-8"), job.job_id))
    return tuple(job.job_id for job in eligible)


@dataclass(frozen=True, slots=True)
class ThroughputGreedy:
    """FairDR's scorer, preview, prune, resume order and fallback with every tenant weight
    fixed to one, so its actions equal FairDR's at eta = 0. It keeps no debt."""

    config: FairDRConfig

    @property
    def name(self) -> str:
        return "throughput-greedy"

    def init_state(self, tenants: Sequence[TenantSpec]) -> GreedyState:
        return GreedyState(_tenant_table(tenants), None, (), False)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: GreedyState
    ) -> tuple[list[Action], GreedyState]:
        state = _observe(view, state, self.config)
        return common.signal_actions(
            view,
            event,
            weights=_unit_weights(view),
            config=self.config,
            fallback=state.prediction_fallback,
        ), state

    def on_headroom(
        self, view: ClusterView, state: GreedyState
    ) -> tuple[list[Action], GreedyState]:
        state = _observe(view, state, self.config)
        return common.greedy_headroom_actions(
            view,
            weights=_unit_weights(view),
            config=self.config,
            fallback=state.prediction_fallback,
        ), state

    def on_charge(self, charge: DirectCharge, state: GreedyState) -> GreedyState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


def _tenant_draws(view: ClusterView) -> dict[str, int]:
    """Per-tenant gpus x active watts over the tenant's candidates, positive draws only."""
    allocations = {allocation.job_id: allocation for allocation in view.allocations}
    jobs = {job.job_id: job for job in view.jobs}
    totals: dict[str, int] = {}
    for job_id in _candidates(view):
        job = jobs[job_id]
        totals[job.tenant] = totals.get(job.tenant, 0) + job.gpus * allocations[job_id].active_gpu_w
    return {tenant: draw for tenant, draw in totals.items() if draw > 0}


type ShareRule = Callable[[int], Mapping[str, Fraction]]
"""The event's need in watts to each tenant's share of it, for the tenants in the split."""


def _share_split(
    config: FairDRConfig,
    view: ClusterView,
    draws: tuple[TenantDraw, ...],
    shares_of: ShareRule,
    pool: tuple[int, ...],
    target_w: int,
    deadline_ms: int,
    fallback: bool,
) -> tuple[int, ...]:
    """Shares in ``draws`` order with signed carry, tenant-local prune and the unpruned tail
    sweep over ``pool``: the per-event split both share baselines run."""
    projection = common.ReservedProjection(view, deadline_ms)
    project = projection.projected

    def pick(selection: Sequence[int], options: Sequence[int]) -> int | None:
        return _greedy_pick(
            view, projection, selection, options, deadline_ms, config=config, fallback=fallback
        )

    need_w = project(()) - target_w
    if need_w <= 0:
        return ()
    tenant_of = {job.job_id: job.tenant for job in view.jobs}
    shares = shares_of(need_w)
    selected: list[int] = []
    carry = Fraction(0)
    for row in draws:
        need = shares[row.tenant] - carry
        own = tuple(job_id for job_id in pool if tenant_of[job_id] == row.tenant)
        before = project(selected)
        mine: list[int] = []
        while before - project((*selected, *mine)) < need:
            chosen = pick((*selected, *mine), own)
            if chosen is None:
                break
            mine.append(chosen)
        changed = True
        while changed:  # tenant-local prune, in reverse selection order
            changed = False
            for job_id in tuple(reversed(mine)):
                reduced = [entry for entry in mine if entry != job_id]
                if before - project((*selected, *reduced)) >= need:
                    mine = reduced
                    changed = True
        carry = before - project((*selected, *mine)) - need
        selected.extend(mine)
    while project(selected) > target_w:  # tail sweep, never pruned
        chosen = pick(selected, pool)
        if chosen is None:
            break
        selected.append(chosen)
    return tuple(selected)


type SplitSelection = Callable[[ClusterView, tuple[int, ...], int, int], tuple[int, ...]]
"""``(view, pool, target_w, deadline_ms)`` to the event's own split over ``pool``."""


def _held_headroom(view: ClusterView, select: SplitSelection) -> list[Action]:
    """The shared skeleton with the event's own split for extra victims and for the
    notice-time re-prune, holding the active event's victims PAUSED until it ends."""
    event = view.active_event

    def resume_order(current: ClusterView) -> tuple[int, ...]:
        held = frozenset(
            job.job_id
            for job in current.jobs
            if event is not None
            and current.now_ms < event.end_ms
            and job.state is JobState.PAUSED
            and job.pause_cause_event_id == event.event_id
        )
        return _default_resume_order(current, held)

    def extra(current: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
        return select(current, _candidates(current), target_w, deadline_ms)

    # The re-prune is the event's own split over the plans that can still be withdrawn.
    return common.headroom_actions(view, select=extra, resume=resume_order, reprune=select)


@dataclass(frozen=True, slots=True)
class PerEventProportional:
    """Each tenant sheds a share of the event's need proportional to its draw, with the
    overshoot of its discrete gangs credited to the next tenant; victims are held until
    the event ends. No memory across events: the split of an event is fixed at its notice
    and used only for that event's re-prunes and extra victims.

    Larger draw sheds first. ``event_orders`` breaks equal draws by each event's seeded
    tenant order, so an equal-draw event's overshoot lands on no tenant systematically;
    without it, equal draws go in tenant byte order, which puts every such event on the
    same tenant when single gangs overshoot."""

    config: FairDRConfig
    event_orders: tuple[EventOrder, ...] | None = None

    def __post_init__(self) -> None:
        if self.event_orders is not None:
            _validate_event_orders(self.event_orders)

    @property
    def name(self) -> str:
        return "per-event-proportional"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ProportionalState:
        table = _tenant_table(tenants)
        if self.event_orders is not None:
            _check_event_orders(self.event_orders, table)
        return ProportionalState(table, None, (), False, None, ())

    def _draws(self, view: ClusterView, event_id: int) -> tuple[TenantDraw, ...]:
        """Tenants with positive draw, larger draw first, then the event's tie order."""
        tie = _tie_rank(self.event_orders, event_id)
        rows = [TenantDraw(tenant, draw) for tenant, draw in _tenant_draws(view).items()]
        rows.sort(key=lambda row: (-row.draw_w, tie(row.tenant)))
        return tuple(rows)

    def _split(
        self,
        view: ClusterView,
        draws: tuple[TenantDraw, ...],
        pool: tuple[int, ...],
        target_w: int,
        deadline_ms: int,
        fallback: bool,
    ) -> tuple[int, ...]:
        """Shares by draw, carry, tenant-local prune and the tail sweep over ``pool``."""
        total = sum(row.draw_w for row in draws)

        def shares_of(need_w: int) -> dict[str, Fraction]:
            return {row.tenant: Fraction(need_w * row.draw_w, total) for row in draws}

        return _share_split(
            self.config, view, draws, shares_of, pool, target_w, deadline_ms, fallback
        )

    def _event_draws(self, view: ClusterView, state: ProportionalState) -> tuple[TenantDraw, ...]:
        event = view.active_event
        if event is None:
            return ()
        if state.event_id == event.event_id:
            return state.draws
        return self._draws(view, event.event_id)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ProportionalState
    ) -> tuple[list[Action], ProportionalState]:
        state = _observe(view, state, self.config)
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        draws = self._draws(view, event.event_id)
        state = replace(state, event_id=event.event_id, draws=draws)
        selected = self._split(
            view,
            draws,
            _candidates(view),
            event.target_w,
            event.start_ms,
            state.prediction_fallback,
        )
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: ProportionalState
    ) -> tuple[list[Action], ProportionalState]:
        state = _observe(view, state, self.config)
        draws = self._event_draws(view, state)
        fallback = state.prediction_fallback

        def select(
            current: ClusterView, pool: tuple[int, ...], target_w: int, deadline_ms: int
        ) -> tuple[int, ...]:
            return self._split(current, draws, pool, target_w, deadline_ms, fallback)

        return _held_headroom(view, select), state

    def on_charge(self, charge: DirectCharge, state: ProportionalState) -> ProportionalState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


def equal_cap_shares(
    draws: Sequence[TenantDraw], quotas: Mapping[str, int], need_w: int
) -> dict[str, Fraction]:
    """Each tenant's overage above one common cap per quota GPU, ``max(draw_u - L *
    quota_u, 0)``, at the level ``L >= 0`` where the overages sum to ``need_w``; every draw
    when the need meets their total. Exact: the level is found over the tenants in
    descending draw per quota GPU, the order in which they rise above it."""
    common._require_int("need_w", need_w)
    total = sum(row.draw_w for row in draws)
    if need_w >= total:
        return {row.tenant: Fraction(row.draw_w) for row in draws}
    ranked = sorted(draws, key=lambda row: (-Fraction(row.draw_w, quotas[row.tenant]), row.tenant))
    level = Fraction(0)
    draw_sum = quota_sum = 0
    for index, row in enumerate(ranked):
        draw_sum += row.draw_w
        quota_sum += quotas[row.tenant]
        level = Fraction(draw_sum - need_w, quota_sum)
        following = ranked[index + 1] if index + 1 < len(ranked) else None
        if following is None or level >= Fraction(following.draw_w, quotas[following.tenant]):
            break
    return {
        row.tenant: max(Fraction(row.draw_w) - level * quotas[row.tenant], Fraction(0))
        for row in draws
    }


@dataclass(frozen=True, slots=True)
class EqualCapByEntitlement:
    """Carbon Responder's B1 (Eq. 9) and HyPP's PropR1, with entitlement = quota.

    Every tenant is capped at the same draw per quota GPU, at the level where the overage
    above that cap meets the event's need, so tenant u owes ``max(draw_u - L * quota_u, 0)``
    and a tenant drawing below the level owes nothing. The owed shares then split as in
    per-event proportional: greedy rank within the tenant, overshoot carried to the next
    tenant, tenant-local prune, an unpruned tail sweep and victims held until the event
    ends. No memory across events. Tenants shed in descending draw per quota GPU, ties by
    the event's seeded order (``event_orders``), else tenant bytes."""

    config: FairDRConfig
    event_orders: tuple[EventOrder, ...] | None = None

    def __post_init__(self) -> None:
        if self.event_orders is not None:
            _validate_event_orders(self.event_orders)

    @property
    def name(self) -> str:
        return "equal-cap"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ProportionalState:
        table = _tenant_table(tenants)
        if self.event_orders is not None:
            _check_event_orders(self.event_orders, table)
        return ProportionalState(table, None, (), False, None, ())

    def _draws(
        self, view: ClusterView, event_id: int, quotas: Mapping[str, int]
    ) -> tuple[TenantDraw, ...]:
        """Tenants with positive draw, highest draw per quota GPU first, then the event's
        tie order."""
        tie = _tie_rank(self.event_orders, event_id)
        rows = [TenantDraw(tenant, draw) for tenant, draw in _tenant_draws(view).items()]
        rows.sort(key=lambda row: (-Fraction(row.draw_w, quotas[row.tenant]), tie(row.tenant)))
        return tuple(rows)

    def _split(
        self,
        view: ClusterView,
        state: ProportionalState,
        draws: tuple[TenantDraw, ...],
        pool: tuple[int, ...],
        target_w: int,
        deadline_ms: int,
    ) -> tuple[int, ...]:
        quotas = _quotas(state.tenants)

        def shares_of(need_w: int) -> dict[str, Fraction]:
            return equal_cap_shares(draws, quotas, need_w)

        return _share_split(
            self.config,
            view,
            draws,
            shares_of,
            pool,
            target_w,
            deadline_ms,
            state.prediction_fallback,
        )

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ProportionalState
    ) -> tuple[list[Action], ProportionalState]:
        state = _observe(view, state, self.config)
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        draws = self._draws(view, event.event_id, _quotas(state.tenants))
        state = replace(state, event_id=event.event_id, draws=draws)
        selected = self._split(
            view, state, draws, _candidates(view), event.target_w, event.start_ms
        )
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: ProportionalState
    ) -> tuple[list[Action], ProportionalState]:
        state = _observe(view, state, self.config)
        event = view.active_event
        if event is None:
            draws: tuple[TenantDraw, ...] = ()
        elif state.event_id == event.event_id:
            draws = state.draws
        else:
            draws = self._draws(view, event.event_id, _quotas(state.tenants))

        def select(
            current: ClusterView, pool: tuple[int, ...], target_w: int, deadline_ms: int
        ) -> tuple[int, ...]:
            return self._split(current, state, draws, pool, target_w, deadline_ms)

        return _held_headroom(view, select), state

    def on_charge(self, charge: DirectCharge, state: ProportionalState) -> ProportionalState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


type HyPPMemory = Literal["infinite", "none", "day", "decay"]

DAY_MS = 86_400_000
HYPP_DECAY_HALF_LIFE_MS = 7 * DAY_MS
"""The configured decayed variant's half-life: a week, between a daily reset and the run."""

_HYPP_NAMES: dict[str, str] = {
    "infinite": "hypp-cumulative-watts",
    "none": "hypp-no-memory",
    "day": "hypp-daily-reset",
    "decay": "hypp-decayed",
}
_DECAY_CONTEXT = Context(prec=34, rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True, slots=True)
class HyPPCumulativeWatts:
    """Tenant-first min-max on committed watt-milliseconds per quota GPU: the hard
    (Gamma -> 0) limit of HyPP's Algorithm 1. Each step takes every tenant's greedy-rank
    maximum and picks the one whose tenant has the smallest ratio after the pick, ties to
    the earlier tenant. Prune survivors commit their marginal relief, replayed in
    selection order, times the event time it covers; the commitment is never reconciled
    with what was delivered.

    ``memory`` sets how long commitments count. ``infinite`` (HyPP's billing period is
    the whole run) never forgets. ``none`` clears them at each new event, leaving only
    the water-filling within an event; ``day`` clears them when an event starts on a new
    day of the run clock, ``start_ms // 86,400,000`` (Carbon Responder's planning
    horizon; the run clock's days begin at the trace's local midnight, and the trace's
    time zone is not specified); ``decay`` multiplies them by 2^(-elapsed / half_life_ms)
    before each decision, floored to whole W·ms with a fixed 34-digit Decimal context. A
    finite horizon is applied when a selection is made, so the resume order between events
    uses the commitments as last carried."""

    config: FairDRConfig
    memory: HyPPMemory = "infinite"
    half_life_ms: int = HYPP_DECAY_HALF_LIFE_MS

    def __post_init__(self) -> None:
        if self.memory not in _HYPP_NAMES:
            raise ValueError(f"Unknown HyPP memory horizon {self.memory!r}")
        common._require_int("half_life_ms", self.half_life_ms, minimum=1)

    @property
    def name(self) -> str:
        return _HYPP_NAMES[self.memory]

    def _carried(self, view: ClusterView, event: CurtailmentEvent, state: HyPPState) -> HyPPState:
        """The commitments as this memory horizon carries them into a decision at
        ``view.now_ms`` for ``event``."""
        if self.memory == "infinite":
            return state
        if self.memory == "decay":
            if state.memory_mark is None:
                return replace(state, memory_mark=view.now_ms)
            elapsed = view.now_ms - state.memory_mark
            if elapsed == 0:
                return state
            with localcontext(_DECAY_CONTEXT):
                factor = Decimal(2) ** (Decimal(-elapsed) / Decimal(self.half_life_ms))
                rows = tuple(
                    replace(
                        row,
                        committed_w_ms=int(
                            (Decimal(row.committed_w_ms) * factor).to_integral_value(
                                rounding=ROUND_FLOOR
                            )
                        ),
                    )
                    for row in state.watt_time
                )
            return replace(state, watt_time=rows, memory_mark=view.now_ms)
        mark = event.event_id if self.memory == "none" else event.start_ms // DAY_MS
        if state.memory_mark == mark:
            return state
        rows = tuple(replace(row, committed_w_ms=0) for row in state.watt_time)
        return replace(state, watt_time=rows, memory_mark=mark)

    def init_state(self, tenants: Sequence[TenantSpec]) -> HyPPState:
        rows = tuple(
            TenantWattTime(row.tenant, row.quota_gpus, 0) for row in _tenant_table(tenants)
        )
        return HyPPState(rows, None, (), False)

    def _select(
        self, view: ClusterView, state: HyPPState, target_w: int, deadline_ms: int
    ) -> tuple[tuple[int, ...], HyPPState]:
        event = view.active_event
        if event is None:
            raise ValueError("Selection requires an announced or active event")
        state = self._carried(view, event, state)
        hold_ms = max(0, event.end_ms - deadline_ms)
        pool = _candidates(view)
        tenant_of = {job.job_id: job.tenant for job in view.jobs}
        tentative = {row.tenant: row.committed_w_ms for row in state.watt_time}
        owned = {
            row.tenant: tuple(job_id for job_id in pool if tenant_of[job_id] == row.tenant)
            for row in state.watt_time
        }
        projection = common.ReservedProjection(view, deadline_ms)
        selected: list[int] = []
        while projection.projected(selected) > target_w:
            best: tuple[Fraction, int, int] | None = None
            for row in state.watt_time:
                pick = _greedy_pick(
                    view,
                    projection,
                    selected,
                    owned[row.tenant],
                    deadline_ms,
                    config=self.config,
                    fallback=state.prediction_fallback,
                )
                if pick is None:
                    continue
                relief = projection.relief(selected, pick)
                key = Fraction(tentative[row.tenant] + relief * hold_ms, row.quota_gpus)
                if best is None or key < best[0]:
                    best = (key, pick, relief)
            if best is None:
                break
            _, pick, relief = best
            selected.append(pick)
            tentative[tenant_of[pick]] += relief * hold_ms
        survivors = common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )
        committed = {row.tenant: row.committed_w_ms for row in state.watt_time}
        done: list[int] = []
        for job_id in survivors:
            relief = projection.relief(done, job_id)
            committed[tenant_of[job_id]] += relief * hold_ms
            done.append(job_id)
        rows = tuple(replace(row, committed_w_ms=committed[row.tenant]) for row in state.watt_time)
        return survivors, replace(state, watt_time=rows)

    @staticmethod
    def _resume_order(view: ClusterView, state: HyPPState) -> tuple[int, ...]:
        """Most committed watt-time per quota GPU first, then (state_enter_ms, tenant
        bytes, job_id)."""
        ratio = {
            row.tenant: Fraction(row.committed_w_ms, row.quota_gpus) for row in state.watt_time
        }
        planned = {plan.job_id for plan in view.pause_plans}
        eligible = [
            job for job in view.jobs if job.state is JobState.PAUSED and job.job_id not in planned
        ]
        eligible.sort(
            key=lambda job: (
                -ratio[job.tenant],
                job.state_enter_ms,
                job.tenant.encode("utf-8"),
                job.job_id,
            )
        )
        return tuple(job.job_id for job in eligible)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: HyPPState
    ) -> tuple[list[Action], HyPPState]:
        state = _observe(view, state, self.config)
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        selected, state = self._select(view, state, event.target_w, event.start_ms)
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(self, view: ClusterView, state: HyPPState) -> tuple[list[Action], HyPPState]:
        state = _observe(view, state, self.config)
        after = state

        def select(current: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
            nonlocal after
            selected, after = self._select(current, state, target_w, deadline_ms)
            return selected

        actions = common.headroom_actions(
            view, select=select, resume=lambda current: self._resume_order(current, state)
        )
        return actions, after

    def on_charge(self, charge: DirectCharge, state: HyPPState) -> HyPPState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.watt_time)
            ),
        )


@dataclass(frozen=True, slots=True)
class AstraeaStyle:
    """Astraea's tenant order with Tiresias's job order.

    Tenant order (Astraea, TPDS 2022, Eq. 12 with the Eq. 16 quota share, Alg. 1 Phase 1,
    reversed): the tenant with the most attained GPU time per quota GPU, projected to the
    event's end, sheds first, rescored after each pick. Attainment is allocated GPU time
    read from view.tenant_usage, so finished jobs count.

    Job order (Tiresias, NSDI 2019, continuous 2D-LAS, Pseudocode 1 line 3, reversed):
    within the tenant, the job with the most attained service, gpus x elapsed_ms, yields.
    Astraea's own job fairness (Eq. 15, Alg. 2) needs each job's fair-share integral over
    its lifetime, which depends on the tenant's active-job count between callbacks; the
    view cannot supply that history, so the job order is Tiresias's and is labeled so.

    Positive relief only, then FairDR's prune; the least-served tenant resumes first."""

    @property
    def name(self) -> str:
        return "astraea-style"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ChargeCursorState:
        return ChargeCursorState(_tenant_table(tenants), None)

    @staticmethod
    def _attained(view: ClusterView, state: ChargeCursorState) -> dict[str, int]:
        attained = {usage.tenant: usage.attained_gpu_ms for usage in view.tenant_usage}
        missing = [row.tenant for row in state.tenants if row.tenant not in attained]
        if missing:
            raise ValueError(f"No attained GPU-time for tenant {missing[0]!r}")
        return attained

    def _select(
        self, view: ClusterView, state: ChargeCursorState, target_w: int, deadline_ms: int
    ) -> tuple[int, ...]:
        """Most served tenant by projected ratio, then earliest UTF-8; within it Tiresias's
        most attained service (gpus x elapsed_ms), then lowest job_id; rescored each pick."""
        event = view.active_event
        if event is None:
            raise ValueError("Selection requires an announced or active event")
        attained = self._attained(view, state)
        quotas = _quotas(state.tenants)
        jobs = {job.job_id: job for job in view.jobs}
        pool = _candidates(view)
        projection = common.ReservedProjection(view, deadline_ms)
        selected: list[int] = []
        while projection.projected(selected) > target_w:
            taken = set(selected)
            remaining = [job_id for job_id in pool if job_id not in taken]
            positive = [job_id for job_id, _ in _positive(projection, selected, remaining)]
            if not positive:
                break
            unselected_gpus: dict[str, int] = {}
            for job_id in remaining:
                job = jobs[job_id]
                unselected_gpus[job.tenant] = unselected_gpus.get(job.tenant, 0) + job.gpus

            remaining_ms = event.end_ms - view.now_ms
            ratios = {
                name: Fraction(
                    attained[name] + unselected_gpus[name] * remaining_ms,
                    quotas[name] * event.end_ms,
                )
                for name in sorted({jobs[job_id].tenant for job_id in positive})
            }
            tenant = min(ratios, key=lambda name: (-ratios[name], name.encode("utf-8")))
            selected.append(
                min(
                    (job_id for job_id in positive if jobs[job_id].tenant == tenant),
                    key=lambda job_id: (-jobs[job_id].gpus * jobs[job_id].elapsed_ms, job_id),
                )
            )
        return common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )

    def _resume_order(self, view: ClusterView, state: ChargeCursorState) -> tuple[int, ...]:
        """Least attained GPU-time per quota GPU first, then (state_enter_ms, tenant bytes,
        job_id)."""
        attained = self._attained(view, state)
        quotas = _quotas(state.tenants)
        planned = {plan.job_id for plan in view.pause_plans}
        eligible = [
            job for job in view.jobs if job.state is JobState.PAUSED and job.job_id not in planned
        ]
        eligible.sort(
            key=lambda job: (
                Fraction(attained[job.tenant], quotas[job.tenant]),
                job.state_enter_ms,
                job.tenant.encode("utf-8"),
                job.job_id,
            )
        )
        return tuple(job.job_id for job in eligible)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        selected = self._select(view, state, event.target_w, event.start_ms)
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        return common.headroom_actions(
            view,
            select=lambda current, target_w, deadline_ms: self._select(
                current, state, target_w, deadline_ms
            ),
            resume=lambda current: self._resume_order(current, state),
        ), state

    def on_charge(self, charge: DirectCharge, state: ChargeCursorState) -> ChargeCursorState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


@dataclass(frozen=True, slots=True)
class FixedPriority:
    """Lowest tenant tier sheds first. Tiers come from stream baseline.tenant_tier before
    time zero, one per tenant, sorted by tenant UTF-8 bytes, each in 0 to 2."""

    tenant_tiers: tuple[TenantTier, ...]

    def __post_init__(self) -> None:
        names = [entry.tenant.encode("utf-8") for entry in self.tenant_tiers]
        if names != sorted(set(names)):
            raise ValueError("Tenant tiers must be unique and sorted by tenant UTF-8 bytes")
        if any(
            type(entry.tier) is not int or not 0 <= entry.tier <= 2 for entry in self.tenant_tiers
        ):
            raise ValueError("Tenant tiers must be integers from 0 to 2")

    @property
    def name(self) -> str:
        return "fixed-priority"

    def _tier(self, tenant: str) -> int:
        for entry in self.tenant_tiers:
            if entry.tenant == tenant:
                return entry.tier
        raise ValueError(f"Tenant {tenant!r} has no priority tier")

    def init_state(self, tenants: Sequence[TenantSpec]) -> ChargeCursorState:
        table = _tenant_table(tenants)
        for tenant in table:
            self._tier(tenant.tenant)
        return ChargeCursorState(table, None)

    def _select(self, view: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
        """Lowest tier first, then largest marginal relief, tenant bytes and job_id; only
        positive relief; rescored after each pick, then FairDR's prune."""
        planned = {plan.job_id for plan in view.pause_plans}
        candidates = [
            job for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
        ]
        jobs = {job.job_id: job for job in candidates}
        projection = common.ReservedProjection(view, deadline_ms)
        selected: list[int] = []
        while projection.projected(selected) > target_w:
            taken = set(selected)
            ranked = []
            remaining = [job.job_id for job in candidates if job.job_id not in taken]
            for job_id, relief in _positive(projection, selected, remaining):
                job = jobs[job_id]
                key = (self._tier(job.tenant), -relief, job.tenant.encode("utf-8"), job.job_id)
                ranked.append((key, job.job_id))
            if not ranked:
                break
            selected.append(min(ranked)[1])
        return common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )

    def _resume_order(self, view: ClusterView) -> tuple[int, ...]:
        """Eligible PAUSED jobs (no pending plan), highest tier first, then
        (state_enter_ms, tenant bytes, job_id)."""
        planned = {plan.job_id for plan in view.pause_plans}
        eligible = [
            job for job in view.jobs if job.state is JobState.PAUSED and job.job_id not in planned
        ]
        eligible.sort(
            key=lambda job: (
                -self._tier(job.tenant),
                job.state_enter_ms,
                job.tenant.encode("utf-8"),
                job.job_id,
            )
        )
        return tuple(job.job_id for job in eligible)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        selected = self._select(view, event.target_w, event.start_ms)
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        return common.headroom_actions(view, select=self._select, resume=self._resume_order), state

    def on_charge(self, charge: DirectCharge, state: ChargeCursorState) -> ChargeCursorState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


@dataclass(frozen=True, slots=True)
class RoundRobinBurden:
    """A tenant pointer that persists across events, starting at the first tenant by UTF-8
    bytes and advancing past the tenant of the last surviving victim."""

    @property
    def name(self) -> str:
        return "round-robin-burden"

    def init_state(self, tenants: Sequence[TenantSpec]) -> RoundRobinState:
        return RoundRobinState(0, _tenant_table(tenants), None)

    @staticmethod
    def _select(
        view: ClusterView, state: RoundRobinState, target_w: int, deadline_ms: int
    ) -> tuple[tuple[int, ...], RoundRobinState]:
        """Each turn the pointed tenant gives up its largest-relief candidate (then lowest
        job_id) if it has one with positive relief; stop once compliant or after a full
        round without a pick. FairDR's prune follows, and the pointer moves past the tenant
        of the last survivor, so a tenant whose pick was pruned keeps its turn."""
        names = [row.tenant for row in state.tenants]
        count = len(names)
        if not 0 <= state.pointer < count:
            raise ValueError("Round-robin pointer is outside the tenant table")
        tenant_of = {job.job_id: job.tenant for job in view.jobs}
        pool = _candidates(view)
        owned = {name: [job_id for job_id in pool if tenant_of[job_id] == name] for name in names}
        projection = common.ReservedProjection(view, deadline_ms)
        selected: list[int] = []
        pointer, idle = state.pointer, 0
        while idle < count and projection.projected(selected) > target_w:
            taken = set(selected)
            remaining = [job_id for job_id in owned[names[pointer]] if job_id not in taken]
            ranked = [
                (-relief, job_id) for job_id, relief in _positive(projection, selected, remaining)
            ]
            if ranked:
                selected.append(min(ranked)[1])
                idle = 0
            else:
                idle += 1
            pointer = (pointer + 1) % count
        survivors = common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )
        if survivors:
            state = replace(state, pointer=(names.index(tenant_of[survivors[-1]]) + 1) % count)
        return survivors, state

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: RoundRobinState
    ) -> tuple[list[Action], RoundRobinState]:
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        selected, state = self._select(view, state, event.target_w, event.start_ms)
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: RoundRobinState
    ) -> tuple[list[Action], RoundRobinState]:
        after = state

        def select(current: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
            nonlocal after
            selected, after = self._select(current, state, target_w, deadline_ms)
            return selected

        return common.headroom_actions(view, select=select, resume=_default_resume_order), after

    def on_charge(self, charge: DirectCharge, state: RoundRobinState) -> RoundRobinState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


@dataclass(frozen=True, slots=True)
class RandomVictim:
    """HyPP's RandR floor (Sun, Ren, Wu, IEEE TCC 2020, section 4.1): repeatedly pick a
    random tenant and cut it as much as possible until the emergency clears.

    The random tenant order is the event's seeded order (``event_orders``, stream
    ``baseline.event_tenant_order``, materialized before time zero). Each tenant in turn
    gives up its candidates with positive relief, largest marginal relief first, then
    lowest job_id, until the projection is compliant; FairDR's prune follows. Extra victims
    during the event continue in the same order. No memory, no performance model; the
    default resume order."""

    event_orders: tuple[EventOrder, ...]

    def __post_init__(self) -> None:
        _validate_event_orders(self.event_orders)

    @property
    def name(self) -> str:
        return "random-victim"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ChargeCursorState:
        table = _tenant_table(tenants)
        _check_event_orders(self.event_orders, table)
        return ChargeCursorState(table, None)

    def _select(self, view: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
        event = view.active_event
        if event is None:
            raise ValueError("Selection requires an announced or active event")
        projection = common.ReservedProjection(view, deadline_ms)
        if projection.projected(()) <= target_w:
            return ()
        order = next(
            (entry for entry in self.event_orders if entry.event_id == event.event_id), None
        )
        if order is None:
            raise ValueError(f"No seeded tenant order for event {event.event_id}")
        tenant_of = {job.job_id: job.tenant for job in view.jobs}
        pool = _candidates(view)
        selected: list[int] = []
        for tenant in order.tenants:
            own = [job_id for job_id in pool if tenant_of[job_id] == tenant]
            while projection.projected(selected) > target_w:
                taken = set(selected)
                ranked = [
                    (-relief, job_id)
                    for job_id, relief in _positive(
                        projection, selected, [job_id for job_id in own if job_id not in taken]
                    )
                ]
                if not ranked:
                    break
                selected.append(min(ranked)[1])
        return common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        return [
            Pause(job_id) for job_id in self._select(view, event.target_w, event.start_ms)
        ], state

    def on_headroom(
        self, view: ClusterView, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        return common.headroom_actions(
            view, select=self._select, resume=_default_resume_order
        ), state

    def on_charge(self, charge: DirectCharge, state: ChargeCursorState) -> ChargeCursorState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


@dataclass(frozen=True, slots=True)
class ThemisStyle:
    """Themis's finish-time fairness (Mahajan et al., NSDI 2020), tenant level, as a shed.

    Each tenant is a Themis app. Its projected finish-time ratio is
    ``rho_u = sum_j g_j * T_sh_j / sum_j g_j * T_id_j`` over its live jobs, where
    ``T_sh_j`` is the wall time since submission plus the predicted remaining service, plus
    the job's estimated pause delay if it is paused for the event (or already planned to
    be), and ``T_id_j`` is the ideal duration on a 1/N share of the tenant's partition,
    ``fairdr.metrics.fairshare.ideal_finish_ms(0, max(predicted service, floor), D_u /
    quota_u)`` with D_u the GPUs demanded by the tenant's live jobs: the scheduler-
    independent reference's own formula, with the demand at the decision standing in for
    its time average over each job's life, which needs the whole workload. With equal job
    sizes this is Themis's ``max(1, N * g / quota)``.

    Selection is greedy min-max: each pick is the positive-relief candidate whose pause
    leaves the smallest maximum ratio over tenants, then the smallest ratio for its own
    tenant, larger relief, tenant bytes and job_id. As Themis offers resources only to
    the 1 - f fraction of apps worst off (Pseudocode 1, line 17), the floor((1 - f) * N)
    tenants with the highest current ratio are protected: victims come from the others
    first, and from the protected tenants only if the others cannot meet the target.
    FairDR's prune follows. The auction and its hidden payments have no counterpart here:
    the operator, not the tenant, holds the predictions. The worst-off tenant resumes first.
    """

    config: FairDRConfig
    fair_fraction: Fraction = Fraction(4, 5)

    def __post_init__(self) -> None:
        if not isinstance(self.fair_fraction, Fraction) or not 0 <= self.fair_fraction <= 1:
            raise ValueError("The fairness knob f must be a Fraction in [0, 1]")

    @property
    def name(self) -> str:
        return "themis-style"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ChargeCursorState:
        return ChargeCursorState(_tenant_table(tenants), None)

    def _ratios(
        self,
        view: ClusterView,
        quotas: Mapping[str, int],
        delays: Mapping[int, int],
    ) -> tuple[dict[str, tuple[int, Fraction]], dict[str, Fraction]]:
        """Each tenant's sum g * T_sh (integer ms) and sum g * T_id (exact) without further
        pauses, and its ratio. ``delays`` holds the jobs already planned to pause, with
        their estimated delays."""
        floor = self.config.slowdown_floor_ms
        live: dict[str, list[JobView]] = {}
        for job in view.jobs:
            live.setdefault(job.tenant, []).append(job)
        parts: dict[str, tuple[int, Fraction]] = {}
        for tenant, jobs in live.items():
            contention = Fraction(sum(job.gpus for job in jobs), quotas[tenant])
            shared = sum(
                job.gpus
                * (view.now_ms - job.submit_ms + job.est_remaining_ms + delays.get(job.job_id, 0))
                for job in jobs
            )
            ideal = sum(
                (
                    job.gpus * ideal_finish_ms(0, max(job.predicted_service_ms, floor), contention)
                    for job in jobs
                ),
                Fraction(0),
            )
            parts[tenant] = (shared, ideal)
        return parts, {tenant: shared / ideal for tenant, (shared, ideal) in parts.items()}

    def _select(
        self, view: ClusterView, state: ChargeCursorState, target_w: int, deadline_ms: int
    ) -> tuple[int, ...]:
        """Greedy min-max on projected finish-time ratios, unprotected tenants first."""
        event = view.active_event
        if event is None:
            raise ValueError("Selection requires an announced or active event")
        quotas = _quotas(state.tenants)
        jobs = {job.job_id: job for job in view.jobs}
        planned = {
            plan.job_id: common._estimated_cost(
                jobs[plan.job_id], view, max(view.now_ms, plan.deadline_ms), fallback=False
            )[0]
            for plan in view.pause_plans
            if plan.cause_event_id == event.event_id
            and plan.job_id in jobs
            and jobs[plan.job_id].state in _ALLOCATED
        }
        parts, base = self._ratios(view, quotas, planned)
        ranked = sorted(base, key=lambda tenant: (-base[tenant], tenant.encode("utf-8")))
        protected = set(ranked[: int((1 - self.fair_fraction) * len(ranked))])
        pool = _candidates(view)
        projection = common.ReservedProjection(view, deadline_ms)
        delay = {
            job_id: common._estimated_cost(jobs[job_id], view, deadline_ms, fallback=False)[0]
            for job_id in pool
        }
        shared = {tenant: numerator for tenant, (numerator, _) in parts.items()}
        selected: list[int] = []
        for allowed in (lambda tenant: tenant not in protected, lambda tenant: True):
            while projection.projected(selected) > target_w:
                taken = set(selected)
                options = [
                    job_id
                    for job_id in pool
                    if job_id not in taken and allowed(jobs[job_id].tenant)
                ]
                current = {tenant: shared[tenant] / parts[tenant][1] for tenant in parts}
                best: tuple[tuple[Fraction, Fraction, int, bytes, int], int] | None = None
                for job_id, relief in _positive(projection, selected, options):
                    job = jobs[job_id]
                    mine = (shared[job.tenant] + job.gpus * delay[job_id]) / parts[job.tenant][1]
                    others = max(
                        (ratio for tenant, ratio in current.items() if tenant != job.tenant),
                        default=Fraction(0),
                    )
                    key = (max(mine, others), mine, -relief, job.tenant.encode("utf-8"), job_id)
                    if best is None or key < best[0]:
                        best = (key, job_id)
                if best is None:
                    break
                chosen = jobs[best[1]]
                selected.append(chosen.job_id)
                shared[chosen.tenant] += chosen.gpus * delay[chosen.job_id]
        return common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )

    def _resume_order(self, view: ClusterView, state: ChargeCursorState) -> tuple[int, ...]:
        """Highest current finish-time ratio first, then (state_enter_ms, tenant bytes,
        job_id)."""
        _, ratios = self._ratios(view, _quotas(state.tenants), {})
        planned = {plan.job_id for plan in view.pause_plans}
        eligible = [
            job for job in view.jobs if job.state is JobState.PAUSED and job.job_id not in planned
        ]
        eligible.sort(
            key=lambda job: (
                -ratios[job.tenant],
                job.state_enter_ms,
                job.tenant.encode("utf-8"),
                job.job_id,
            )
        )
        return tuple(job.job_id for job in eligible)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        selected = self._select(view, state, event.target_w, event.start_ms)
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        return common.headroom_actions(
            view,
            select=lambda current, target_w, deadline_ms: self._select(
                current, state, target_w, deadline_ms
            ),
            resume=lambda current: self._resume_order(current, state),
        ), state

    def on_charge(self, charge: DirectCharge, state: ChargeCursorState) -> ChargeCursorState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )


@dataclass(frozen=True, slots=True)
class EventLoad:
    """A calendar event's reference draw: the zero-event reference's power at the event's
    start, which the calendar was calibrated from (the ``P_ref`` column)."""

    event_id: int
    reference_w: int


@dataclass(frozen=True, slots=True)
class HorizonPlanner:
    """A receding-horizon planner in the greedy rank's currency, with and without a forecast.

    Each decision commits only the current event's pause set, chosen by the shared rescored
    greedy loop with Reprieve's harm at weight one, ``delta_j + lambda * c_j``, plus the
    cost the pause induces at later events. Reprieve's prune follows.

    **The forecast** (``forecast`` with ``calendar`` and ``loads``) is the calendar and the
    load at each later event: every event that starts once the current one ends, with its
    target and its reference draw ``P_ref`` (``loads``), the zero-event reference's power at
    the event's start. It is an oracle day-ahead load forecast, the strongest a planner
    could have, so a finding that the forecast arm's advantage vanishes under runtime
    prediction error is conservative. A later event's baseline need is
    ``max(0, P_ref - target)``. An event without a load falls back to the draw of the live
    allocated jobs predicted to still run then.

    **Induced cost.** A pause that pushes job j's predicted finish past a later event's
    start (a spill) keeps j drawing there, but only for the slots that queued work would
    not have refilled anyway: per tenant partition, the queued jobs (earlier victims first,
    then the FIFO queue) are admitted in order, first fit by GPU count, into the GPUs not
    held at the event's start by the live jobs predicted to still run, with and without j's
    slots; j adds ``freeable_j`` times the unrefilled share of its GPUs. The projection
    ignores node fragmentation, EASY reservations, the power guard, queued jobs' own
    finishes before the event and future arrivals, and it treats several spills in one
    partition independently. The event's need is the baseline need plus the unrefilled
    spill draw of the selection, and the pause costs ``price * (need(S + j) - need(S))``.
    The price is the harm per watt of the cheapest known relief at that event: the
    cheapest live job predicted to still run there, or re-pausing j itself, which by
    definition runs there; each at the event's hold with a full notice.

    Finish times come from the predicted remaining service, and the predictions are used
    even in fallback mode, so prediction error degrades the forecast. ``horizon_ms``, when
    given, keeps only later events starting before ``now + horizon_ms``, for a sensitivity
    analysis. Without a forecast, or with no later event, the planner takes
    throughput-greedy's own code path and returns exactly its actions; the completion
    window and fallback flag are kept as throughput-greedy keeps them."""

    config: FairDRConfig
    forecast: bool
    calendar: tuple[CurtailmentEvent, ...] = ()
    horizon_ms: int | None = None
    loads: tuple[EventLoad, ...] = ()

    def __post_init__(self) -> None:
        if self.horizon_ms is not None:
            common._require_int("horizon_ms", self.horizon_ms, minimum=1)
        if not self.forecast and (self.calendar or self.loads):
            raise ValueError("The no-forecast arm is given no calendar or loads")
        ids = [event.event_id for event in self.calendar]
        if len(set(ids)) != len(ids):
            raise ValueError("Calendar event IDs must be unique")
        loaded = [load.event_id for load in self.loads]
        if len(set(loaded)) != len(loaded) or not set(loaded) <= set(ids):
            raise ValueError("Loads name calendar events, once each")
        for load in self.loads:
            common._require_int("reference_w", load.reference_w)

    @property
    def name(self) -> str:
        return "horizon-planner" if self.forecast else "horizon-planner-no-forecast"

    def init_state(self, tenants: Sequence[TenantSpec]) -> GreedyState:
        return GreedyState(_tenant_table(tenants), None, (), False)

    def _future(self, view: ClusterView, event: CurtailmentEvent) -> tuple[CurtailmentEvent, ...]:
        """Calendar events starting once ``event`` ends, and before ``now + horizon_ms``
        when a window is set."""
        return tuple(
            sorted(
                (
                    entry
                    for entry in self.calendar
                    if entry.event_id != event.event_id
                    and event.end_ms <= entry.start_ms
                    and (self.horizon_ms is None or entry.start_ms < view.now_ms + self.horizon_ms)
                ),
                key=lambda entry: (entry.start_ms, entry.event_id),
            )
        )

    def _future_cost(self, job: JobView, hold_ms: int, *, fallback: bool) -> Decimal:
        """The greedy rank's denominator for pausing ``job`` at a later event with a full
        notice: hold, then its checkpoint stall and restore."""
        overhead = job.ckpt_stall_ms + job.restore_ms
        with localcontext(common._CONTEXT):
            cost = Decimal(job.gpus * overhead)
            if fallback:
                return Decimal(job.gpus * hold_ms) + cost
            delta = Decimal(hold_ms + overhead) / Decimal(
                max(job.predicted_service_ms, self.config.slowdown_floor_ms)
            )
            return delta + self.config.lambda_per_gpu_ms * cost

    def _induced(
        self,
        view: ClusterView,
        future: tuple[CurtailmentEvent, ...],
        deadline_ms: int,
        fallback: bool,
    ) -> common.ExtraCost:
        """Each candidate's induced cost at the later events, given a selection: the price
        times the need its unrefilled spill draw adds at each later event."""
        event = view.active_event
        assert event is not None
        jobs = {job.job_id: job for job in view.jobs}
        allocated = [job for job in view.jobs if job.state in _ALLOCATED]
        finish = {job.job_id: view.now_ms + job.est_remaining_ms for job in allocated}
        for plan in view.pause_plans:
            if plan.cause_event_id == event.event_id and plan.job_id in finish:
                job = jobs[plan.job_id]
                hold = max(0, event.end_ms - max(view.now_ms, plan.deadline_ms))
                finish[plan.job_id] += hold + job.ckpt_stall_ms + job.restore_ms
        quotas = {spec.tenant: spec.quota_gpus for spec in view.tenants}
        loads = {load.event_id: load.reference_w for load in self.loads}
        planned = {plan.job_id for plan in view.pause_plans}
        waiting: dict[str, list[int]] = {}
        for job in sorted(
            (
                job
                for job in view.jobs
                if (job.state is JobState.PAUSED and job.job_id not in planned)
                or job.state in (JobState.QUEUED, JobState.DEFERRED)
            ),
            key=lambda job: (
                job.state is not JobState.PAUSED,
                job.state_enter_ms if job.state is JobState.PAUSED else job.submit_ms,
                job.job_id,
            ),
        ):
            waiting.setdefault(job.tenant, []).append(job.gpus)

        def admitted(tenant: str, capacity: int) -> int:
            """GPUs the tenant's waiting jobs take, in order, first fit by count."""
            taken = 0
            for gpus in waiting.get(tenant, ()):
                if taken + gpus <= capacity:
                    taken += gpus
            return taken

        base: list[int] = []
        held: list[dict[str, int]] = []
        prices: list[Decimal | None] = []
        with localcontext(common._CONTEXT):
            for later in future:
                hold = later.end_ms - later.start_ms
                running = [job for job in allocated if finish[job.job_id] > later.start_ms]
                if later.event_id in loads:
                    base.append(loads[later.event_id])
                else:
                    ended = sum(job.freeable_w for job in allocated) - sum(
                        job.freeable_w for job in running
                    )
                    base.append(view.reserved_power_w - ended)
                gpus: dict[str, int] = {}
                for job in running:
                    gpus[job.tenant] = gpus.get(job.tenant, 0) + job.gpus
                held.append(gpus)
                costs = [
                    self._future_cost(job, hold, fallback=fallback) / Decimal(job.freeable_w)
                    for job in running
                    if job.freeable_w > 0
                ]
                prices.append(min(costs) if costs else None)
        spills: dict[int, tuple[int, ...]] = {}

        def spill(job_id: int) -> tuple[int, ...]:
            """The draw pausing the job now adds at each later event: zero unless the pause
            moves its predicted finish past the event's start, and then its freeable watts
            times the share of its GPUs that waiting jobs would not have refilled."""
            if job_id not in spills:
                job = jobs[job_id]
                delay = common._estimated_cost(job, view, deadline_ms, fallback=fallback)[0]
                added: list[int] = []
                for index, later in enumerate(future):
                    if not finish[job_id] <= later.start_ms < finish[job_id] + delay:
                        added.append(0)
                        continue
                    free = quotas[job.tenant] - held[index].get(job.tenant, 0)
                    refill = min(
                        job.gpus,
                        admitted(job.tenant, free) - admitted(job.tenant, free - job.gpus),
                    )
                    added.append(job.freeable_w * (job.gpus - refill) // job.gpus)
                spills[job_id] = tuple(added)
            return spills[job_id]

        def price(job: JobView, index: int) -> Decimal:
            """The cheapest known relief per watt at a later event: a live job still
            running there, or re-pausing ``job``, which runs there."""
            later = future[index]
            own = self._future_cost(job, later.end_ms - later.start_ms, fallback=fallback)
            with localcontext(common._CONTEXT):
                own /= Decimal(job.freeable_w)
                cheapest = prices[index]
                return own if cheapest is None else min(own, cheapest)

        def induced(job_id: int, selection: tuple[int, ...]) -> Decimal:
            added = spill(job_id)
            if not any(added):
                return Decimal(0)
            total = Decimal(0)
            with localcontext(common._CONTEXT):
                for index, later in enumerate(future):
                    if not added[index]:
                        continue
                    draw = base[index] + sum(spill(other)[index] for other in selection)
                    before = max(0, draw - later.target_w)
                    after = max(0, draw + added[index] - later.target_w)
                    if after > before:
                        total += price(jobs[job_id], index) * (after - before)
            return total

        return induced

    def _plan(
        self,
        view: ClusterView,
        target_w: int,
        deadline_ms: int,
        future: tuple[CurtailmentEvent, ...],
        fallback: bool,
    ) -> tuple[int, ...]:
        projection = common.ReservedProjection(view, deadline_ms)
        selected = common.select_greedy(
            view,
            target_w=target_w,
            deadline_ms=deadline_ms,
            weights=_unit_weights(view),
            candidates=_candidates(view),
            config=self.config,
            fallback=fallback,
            projection=projection,
            extra=self._induced(view, future, deadline_ms, fallback),
        )
        return common.prune(
            view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
        )

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: GreedyState
    ) -> tuple[list[Action], GreedyState]:
        state = _observe(view, state, self.config)
        weights = _unit_weights(view)
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        future = self._future(view, event)
        if not future:
            return common.signal_actions(
                view, event, weights=weights, config=self.config, fallback=state.prediction_fallback
            ), state
        selected = self._plan(
            view, event.target_w, event.start_ms, future, state.prediction_fallback
        )
        return [Pause(job_id) for job_id in selected], state

    def on_headroom(
        self, view: ClusterView, state: GreedyState
    ) -> tuple[list[Action], GreedyState]:
        state = _observe(view, state, self.config)
        weights = _unit_weights(view)
        fallback = state.prediction_fallback
        event = view.active_event
        future = () if event is None else self._future(view, event)
        if not future:
            return common.greedy_headroom_actions(
                view, weights=weights, config=self.config, fallback=fallback
            ), state

        def select(current: ClusterView, target_w: int, deadline_ms: int) -> tuple[int, ...]:
            return self._plan(current, target_w, deadline_ms, future, fallback)

        return common.headroom_actions(
            view,
            select=select,
            resume=lambda current: common.resume_order(current, weights=weights),
        ), state

    def on_charge(self, charge: DirectCharge, state: GreedyState) -> GreedyState:
        return replace(
            state,
            last_charge_record_id=_charge_cursor(
                charge, state.last_charge_record_id, _quotas(state.tenants)
            ),
        )
