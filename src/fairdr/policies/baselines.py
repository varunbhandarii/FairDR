"""Baseline curtailment policies. Each satisfies CurtailmentPolicy[State]; behavior is not
implemented yet. Greedy-rank baselines call fairdr.policies.common, never a copy of it."""

from collections.abc import Sequence
from dataclasses import dataclass

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge
from fairdr.policies.api import Action, ClusterView, CompletionObservation

_NOT_IMPLEMENTED = "Baseline behavior is not implemented"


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


@dataclass(frozen=True, slots=True)
class ThroughputGreedy:
    """FairDR's scorer, preview, prune and fallback with every tenant weight fixed to one."""

    config: FairDRConfig

    @property
    def name(self) -> str:
        return "throughput-greedy"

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
