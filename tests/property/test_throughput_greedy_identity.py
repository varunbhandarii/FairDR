"""Throughput-greedy returns FairDR's actions and fallback flags at eta = 0 in every
callback, even after FairDR has accrued unequal debt (baselines section 3)."""

from dataclasses import dataclass, replace
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import TenantSpec
from fairdr.model.records import DirectCharge
from fairdr.policies.api import ClusterView
from fairdr.policies.baselines import GreedyState, ThroughputGreedy
from fairdr.policies.fairdr import FairDR, FairDRState
from tests.fixtures.views import TENANT_NAMES, cluster_views, tenants
from tests.policy_cases import MINUTE, toy1, toy2

CONFIG = FairDRConfig(eta=Decimal(0))


@dataclass(frozen=True, slots=True)
class Step:
    charges: tuple[DirectCharge, ...]
    view: ClusterView
    signal: bool


@st.composite
def callback_runs(draw: st.DrawFn) -> tuple[tuple[TenantSpec, ...], tuple[Step, ...]]:
    """Callbacks on views of one cluster, each preceded by charges to random tenants."""
    names = draw(st.lists(st.sampled_from(TENANT_NAMES), min_size=1, max_size=3, unique=True))
    specs = tenants(*((name, draw(st.integers(1, 2))) for name in names))
    steps: list[Step] = []
    record_id = clock = 0
    for index in range(draw(st.integers(1, 4))):
        charges: list[DirectCharge] = []
        for _ in range(draw(st.integers(0, 3))):
            spec = draw(st.sampled_from(specs))
            gpus = draw(st.integers(1, spec.quota_gpus))
            duration = draw(st.integers(0, 10 * MINUTE))
            record_id += draw(st.integers(1, 3))
            if draw(st.booleans()):
                start = end = clock
                kind = "rollback"
            else:
                # Disjoint intervals keep every tenant's slot-time slices aligned.
                start, end = clock, clock + duration
                clock = end
                kind = draw(st.sampled_from(("pause", "defer", "signal_checkpoint", "restore")))
            charges.append(
                DirectCharge(
                    record_id, 1, 0, spec.tenant, kind, start, end, duration, gpus, gpus * duration
                )
            )
        view = draw(cluster_views(tenant_specs=specs, first_completion_id=1000 * (index + 1)))
        noticed = view.active_event is not None and view.cap_w is None
        steps.append(Step(tuple(charges), view, noticed and draw(st.booleans())))
    return specs, tuple(steps)


def _replay(
    specs: tuple[TenantSpec, ...], steps: tuple[Step, ...]
) -> tuple[FairDRState, GreedyState]:
    fairdr, greedy = FairDR(CONFIG), ThroughputGreedy(CONFIG)
    debts, window = fairdr.init_state(specs), greedy.init_state(specs)
    for step in steps:
        for record in step.charges:
            debts = fairdr.on_charge(record, debts)
            window = greedy.on_charge(record, window)
        if step.signal:
            assert step.view.active_event is not None
            expected, debts = fairdr.on_signal(step.view, step.view.active_event, debts)
            actual, window = greedy.on_signal(step.view, step.view.active_event, window)
        else:
            expected, debts = fairdr.on_headroom(step.view, debts)
            actual, window = greedy.on_headroom(step.view, window)
        assert actual == expected
        assert window.prediction_fallback == debts.prediction_fallback
        assert window.completions == debts.completions
        assert window.last_charge_record_id == debts.last_charge_record_id
    return debts, window


@settings(max_examples=1000)
@given(callback_runs())
def test_every_callback_matches_fairdr_at_eta_zero(
    run: tuple[tuple[TenantSpec, ...], tuple[Step, ...]],
) -> None:
    _replay(*run)


def test_both_toys_match_fairdr_at_eta_zero_with_unequal_debt() -> None:
    for value in (toy1(), toy2()):
        assert value.active_event is not None
        event = value.active_event
        heavy = value.tenants[0]
        charges = (
            DirectCharge(1, 1, 0, heavy.tenant, "rollback", 0, 0, MINUTE, 1, MINUTE),
            DirectCharge(2, 1, 0, heavy.tenant, "pause", 0, MINUTE, MINUTE, 2, 2 * MINUTE),
        )
        active = replace(
            value,
            now_ms=event.start_ms,
            cap_w=event.target_w,
            announced_target_w=None,
        )
        debts, _ = _replay(
            value.tenants,
            (Step(charges, value, True), Step((), active, False)),
        )
        assert debts.debts[0].charged_gpu_ms > 0
