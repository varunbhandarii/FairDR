"""Baseline curtailment policies. Each satisfies CurtailmentPolicy[State]; a baseline whose
behavior is not implemented raises NotImplementedError. Greedy-rank baselines call
fairdr.policies.common, never a copy of it."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobState
from fairdr.policies import common
from fairdr.policies.api import (
    Action,
    CancelPause,
    ClusterView,
    CompletionObservation,
    Pause,
    Resume,
)

_NOT_IMPLEMENTED = "Baseline behavior is not implemented"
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
class TenantWattTime:
    tenant: str
    quota_gpus: int
    committed_w_ms: int


@dataclass(frozen=True, slots=True)
class HyPPState:
    """Committed watt-time per tenant, which doubles as the tenant table."""

    watt_time: tuple[TenantWattTime, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool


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


def _observe(view: ClusterView, state: GreedyState, config: FairDRConfig) -> GreedyState:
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


def _headroom_actions(
    view: ClusterView,
    select: Callable[[ClusterView, int, int], tuple[int, ...]],
    resume_order: Callable[[ClusterView], tuple[int, ...]],
) -> list[Action]:
    """The shared headroom skeleton for a baseline with its own
    victim order and resume order. It follows common.headroom_actions step for step:
    during notice, re-prune this event's withdrawable plans with FairDR's prune and cancel
    the dropped ones; if the projection still exceeds the target, return only those
    cancellations and Pause actions for new victims; otherwise also request every
    eligible resume. Outside an event it only requests resumes.
    """
    event = view.active_event
    if event is None or view.now_ms >= event.end_ms:
        return [Resume(job_id) for job_id in resume_order(view)]
    actions: list[Action] = []
    deadline = max(view.now_ms, event.start_ms)
    if view.now_ms < event.start_ms:
        cancellable = tuple(
            plan.job_id
            for plan in view.pause_plans
            if plan.cause_event_id == event.event_id
            and view.now_ms
            < (
                plan.checkpoint_begin_ms
                if plan.checkpoint_begin_ms is not None
                else plan.deadline_ms
            )
        )
        base = replace(
            view,
            pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancellable),
        )
        kept = common.prune(base, cancellable, target_w=event.target_w, deadline_ms=deadline)
        cancelled = set(cancellable).difference(kept)
        actions.extend(CancelPause(job_id) for job_id in cancellable if job_id in cancelled)
        view = replace(
            view,
            pause_plans=tuple(plan for plan in view.pause_plans if plan.job_id not in cancelled),
        )
    if common.projected_reserved_w(view, (), deadline_ms=deadline) > event.target_w:
        return [*actions, *(Pause(job_id) for job_id in select(view, event.target_w, deadline))]
    return [*actions, *(Resume(job_id) for job_id in resume_order(view))]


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
        return common.headroom_actions(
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


@dataclass(frozen=True, slots=True)
class PerEventProportional:
    """Each tenant sheds a share of the event's need proportional to its draw; no memory."""

    config: FairDRConfig

    @property
    def name(self) -> str:
        return "per-event-proportional"

    def init_state(self, tenants: Sequence[TenantSpec]) -> GreedyState:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: GreedyState
    ) -> tuple[list[Action], GreedyState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_headroom(
        self, view: ClusterView, state: GreedyState
    ) -> tuple[list[Action], GreedyState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_charge(self, charge: DirectCharge, state: GreedyState) -> GreedyState:
        raise NotImplementedError(_NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class HyPPCumulativeWatts:
    """Tenant-first min-max on committed watt-milliseconds per quota GPU."""

    config: FairDRConfig

    @property
    def name(self) -> str:
        return "hypp-cumulative-watts"

    def init_state(self, tenants: Sequence[TenantSpec]) -> HyPPState:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: HyPPState
    ) -> tuple[list[Action], HyPPState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_headroom(self, view: ClusterView, state: HyPPState) -> tuple[list[Action], HyPPState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_charge(self, charge: DirectCharge, state: HyPPState) -> HyPPState:
        raise NotImplementedError(_NOT_IMPLEMENTED)


@dataclass(frozen=True, slots=True)
class AstraeaStyle:
    """The tenant with the most attained GPU-time per quota GPU sheds first."""

    @property
    def name(self) -> str:
        return "astraea-style"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ChargeCursorState:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_headroom(
        self, view: ClusterView, state: ChargeCursorState
    ) -> tuple[list[Action], ChargeCursorState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_charge(self, charge: DirectCharge, state: ChargeCursorState) -> ChargeCursorState:
        raise NotImplementedError(_NOT_IMPLEMENTED)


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
        selected: list[int] = []
        while common.projected_reserved_w(view, selected, deadline_ms=deadline_ms) > target_w:
            ranked = []
            for job in candidates:
                if job.job_id in selected:
                    continue
                relief = common.marginal_relief_w(
                    view, selected, job.job_id, deadline_ms=deadline_ms
                )
                if relief > 0:
                    key = (self._tier(job.tenant), -relief, job.tenant.encode("utf-8"), job.job_id)
                    ranked.append((key, job.job_id))
            if not ranked:
                break
            selected.append(min(ranked)[1])
        return common.prune(view, selected, target_w=target_w, deadline_ms=deadline_ms)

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
        return _headroom_actions(view, self._select, self._resume_order), state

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
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: RoundRobinState
    ) -> tuple[list[Action], RoundRobinState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_headroom(
        self, view: ClusterView, state: RoundRobinState
    ) -> tuple[list[Action], RoundRobinState]:
        raise NotImplementedError(_NOT_IMPLEMENTED)

    def on_charge(self, charge: DirectCharge, state: RoundRobinState) -> RoundRobinState:
        raise NotImplementedError(_NOT_IMPLEMENTED)
