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
class PolicyState:
    debts: tuple[TenantDebt, ...]
    last_charge_record_id: int | None
    completions: tuple[CompletionObservation, ...]
    prediction_fallback: bool
    pending_resume_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FairDR:
    config: FairDRConfig

    @property
    def name(self) -> str:
        return "fairdr"

    def init_state(self, tenants: Sequence[TenantSpec]) -> PolicyState:
        raise NotImplementedError("FairDR policy is not implemented")

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: PolicyState
    ) -> tuple[list[Action], PolicyState]:
        raise NotImplementedError("FairDR policy is not implemented")

    def on_headroom(
        self, view: ClusterView, state: PolicyState
    ) -> tuple[list[Action], PolicyState]:
        raise NotImplementedError("FairDR policy is not implemented")

    def on_charge(self, charge: DirectCharge, state: PolicyState) -> PolicyState:
        raise NotImplementedError("FairDR ledger is not implemented")
