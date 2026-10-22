"""FairDR state and method declarations; scheduling behavior is not implemented."""

from collections.abc import Sequence
from dataclasses import dataclass

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge
from fairdr.policies.api import Action, ClusterView, CompletionObservation


@dataclass(frozen=True, slots=True)
class TenantDebt:
    tenant: str
    quota_gpus: int
    charged_gpu_ms: int


@dataclass(frozen=True, slots=True)
class TenantIntervalUsage:
    """Quota GPUs already counted for one tenant's current aligned charge interval.

    Rollback charges neither consume these GPUs nor replace the interval. The engine
    delivers concurrent slot-time slices with identical interval boundaries consecutively.
    """

    tenant: str
    interval_start_ms: int
    interval_end_ms: int
    counted_gpus: int


@dataclass(frozen=True, slots=True)
class FairDRState:
    """Debt ledger, charge cursor and the shared prediction-residual window."""

    debts: tuple[TenantDebt, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool
    interval_usage: tuple[TenantIntervalUsage, ...] = ()


@dataclass(frozen=True, slots=True)
class FairDR:
    config: FairDRConfig

    @property
    def name(self) -> str:
        return "fairdr"

    def init_state(self, tenants: Sequence[TenantSpec]) -> FairDRState:
        raise NotImplementedError("FairDR policy is not implemented")

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        raise NotImplementedError("FairDR policy is not implemented")

    def on_headroom(
        self, view: ClusterView, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        raise NotImplementedError("FairDR policy is not implemented")

    def on_charge(self, charge: DirectCharge, state: FairDRState) -> FairDRState:
        raise NotImplementedError("FairDR ledger is not implemented")
