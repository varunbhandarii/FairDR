"""Frozen copy of fairdr.policies.fairdr before the shared-projection refactor.

Used only as the reference that the refactored module must match decision for decision.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException, localcontext
from fractions import Fraction

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge
from fairdr.policies.api import Action, ClusterView, CompletionObservation
from tests.reference import common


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
        ordered = sorted(tenants, key=lambda tenant: tenant.tenant.encode("utf-8"))
        if not ordered or len({tenant.tenant for tenant in ordered}) != len(ordered):
            raise ValueError("Tenants must be nonempty and unique")
        for tenant in ordered:
            common._require_int("quota_gpus", tenant.quota_gpus, minimum=1)
        return FairDRState(
            tuple(TenantDebt(tenant.tenant, tenant.quota_gpus, 0) for tenant in ordered),
            None,
            (),
            False,
        )

    def _observe(self, view: ClusterView, state: FairDRState) -> FairDRState:
        completions = common.update_observations(
            state.completions, view.new_completions, size=self.config.residual_window
        )
        return replace(
            state,
            completions=completions,
            prediction_fallback=common.prediction_fallback(completions, self.config),
        )

    def _weights(self, state: FairDRState) -> dict[str, Decimal]:
        debts = {
            entry.tenant: Fraction(entry.charged_gpu_ms, entry.quota_gpus) for entry in state.debts
        }
        mean = sum(debts.values(), Fraction(0)) / len(debts)
        if mean == 0 or self.config.eta == 0:
            return {tenant: Decimal(1) for tenant in debts}
        try:
            with localcontext(common._CONTEXT):
                result = {}
                for tenant, debt in debts.items():
                    ratio = debt / mean
                    base = Decimal(1) + Decimal(ratio.numerator) / Decimal(ratio.denominator)
                    result[tenant] = base**self.config.eta
                    if not result[tenant].is_finite():
                        raise ValueError("Nonfinite fairness weight")
                return result
        except DecimalException as error:
            raise ValueError("Fairness weight exceeds the scoring arithmetic range") from error

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        state = self._observe(view, state)
        return common.signal_actions(
            view,
            event,
            weights=self._weights(state),
            config=self.config,
            fallback=state.prediction_fallback,
        ), state

    def on_headroom(
        self, view: ClusterView, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        state = self._observe(view, state)
        return common.headroom_actions(
            view,
            weights=self._weights(state),
            config=self.config,
            fallback=state.prediction_fallback,
        ), state

    def on_charge(self, charge: DirectCharge, state: FairDRState) -> FairDRState:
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
        if (
            state.last_charge_record_id is not None
            and charge.record_id <= state.last_charge_record_id
        ):
            raise ValueError("Charge record IDs must increase strictly")
        if charge.kind not in ("pause", "defer", "signal_checkpoint", "restore", "rollback"):
            raise ValueError("Unknown charge kind")
        if charge.gpu_ms != charge.gpus * charge.duration_ms:
            raise ValueError("Charge GPU-time does not match duration and gang size")
        debts = {entry.tenant: entry for entry in state.debts}
        if charge.tenant not in debts:
            raise ValueError("Charge names an unknown tenant")
        debt = debts[charge.tenant]
        if charge.gpus > debt.quota_gpus:
            raise ValueError("A charged job exceeds its tenant quota")
        usage = {entry.tenant: entry for entry in state.interval_usage}
        if charge.kind == "rollback":
            if charge.interval_start_ms != charge.interval_end_ms:
                raise ValueError("Rollback is an instantaneous lost-work charge")
            increment = charge.gpu_ms
        else:
            if charge.interval_end_ms - charge.interval_start_ms != charge.duration_ms:
                raise ValueError("Slot-time charge must equal its interval duration")
            previous = usage.get(charge.tenant)
            same = previous is not None and (
                previous.interval_start_ms,
                previous.interval_end_ms,
            ) == (charge.interval_start_ms, charge.interval_end_ms)
            if (
                previous is not None
                and not same
                and charge.interval_start_ms < previous.interval_end_ms
            ):
                raise ValueError("Concurrent charge intervals must have aligned boundaries")
            counted = previous.counted_gpus if same and previous is not None else 0
            admitted = min(charge.gpus, debt.quota_gpus - counted)
            increment = admitted * charge.duration_ms
            if charge.duration_ms:
                usage[charge.tenant] = TenantIntervalUsage(
                    charge.tenant,
                    charge.interval_start_ms,
                    charge.interval_end_ms,
                    counted + admitted,
                )
        debts[charge.tenant] = replace(debt, charged_gpu_ms=debt.charged_gpu_ms + increment)

        def order(tenant: str) -> bytes:
            return tenant.encode("utf-8")

        return replace(
            state,
            debts=tuple(debts[name] for name in sorted(debts, key=order)),
            interval_usage=tuple(usage[name] for name in sorted(usage, key=order)),
            last_charge_record_id=charge.record_id,
        )
