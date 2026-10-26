"""Baseline curtailment policies. Each satisfies CurtailmentPolicy[State]; a baseline whose
behavior is not implemented yet raises NotImplementedError. Greedy-rank baselines call
fairdr.policies.common, never a copy of it."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge
from fairdr.policies import common
from fairdr.policies.api import Action, ClusterView, CompletionObservation

_NOT_IMPLEMENTED = "Baseline behavior is not implemented"
_CHARGE_KINDS = ("pause", "defer", "signal_checkpoint", "restore", "rollback")


@dataclass(frozen=True, slots=True)
class GreedyState:
    """Charge cursor plus the shared prediction-residual window."""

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
    watt_time: tuple[TenantWattTime, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool


@dataclass(frozen=True, slots=True)
class ChargeCursorState:
    last_charge_record_id: int | None


@dataclass(frozen=True, slots=True)
class RoundRobinState:
    pointer: int
    last_charge_record_id: int | None


@dataclass(frozen=True, slots=True)
class TenantTier:
    tenant: str
    tier: int


def _require_tenants(tenants: Sequence[TenantSpec]) -> None:
    """Reject the tenant lists FairDR's init_state rejects."""
    if not tenants or len({tenant.tenant for tenant in tenants}) != len(tenants):
        raise ValueError("Tenants must be nonempty and unique")
    for tenant in tenants:
        common._require_int("quota_gpus", tenant.quota_gpus, minimum=1)


def _charge_cursor(charge: DirectCharge, last_record_id: int | None) -> int:
    """Validate a charge record as FairDR does before touching state; return its record ID.

    Baseline states carry no tenant table, so a charge's tenant and quota are left to the
    engine's input validation, which rejects jobs of unknown tenants or above quota.
    """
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
    if charge.kind == "rollback":
        if charge.interval_start_ms != charge.interval_end_ms:
            raise ValueError("Rollback is an instantaneous lost-work charge")
    elif charge.interval_end_ms - charge.interval_start_ms != charge.duration_ms:
        raise ValueError("Slot-time charge must equal its interval duration")
    if not isinstance(charge.tenant, str) or not charge.tenant:
        raise ValueError("Charge names no tenant")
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


@dataclass(frozen=True, slots=True)
class ThroughputGreedy:
    """FairDR's scorer, preview, prune, resume order and fallback with every tenant weight
    fixed to one, so its actions equal FairDR's at eta = 0. It keeps no debt."""

    config: FairDRConfig

    @property
    def name(self) -> str:
        return "throughput-greedy"

    def init_state(self, tenants: Sequence[TenantSpec]) -> GreedyState:
        _require_tenants(tenants)
        return GreedyState(None, (), False)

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
            state, last_charge_record_id=_charge_cursor(charge, state.last_charge_record_id)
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
        if any(not 0 <= entry.tier <= 2 for entry in self.tenant_tiers):
            raise ValueError("Tenant tiers must be integers from 0 to 2")

    @property
    def name(self) -> str:
        return "fixed-priority"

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
