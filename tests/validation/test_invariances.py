"""Exact invariances (validation tests 5 to 8).

5. Multiplying every time quantity by an integer ``k`` multiplies every millisecond output by
   ``k`` and leaves slowdowns unchanged. Scoring parameters carry units, so the slowdown
   floor is multiplied and lambda (per GPU-millisecond) divided by ``k``; ``k`` is a power
   of 2 or 5 so the divided lambda is an exact decimal.
   The policies' own time constants scale with ``k`` (``scenarios.POLICIES``). HyPP's
   daily reset is the exception: its day is a fixed 86,400,000 ms, so the time scaling is
   exact only when consecutive events share a day exactly when their scaled starts do,
   and the test assumes that. HyPP's decay floors the decayed commitments to whole
   W·ms, which does not commute with either scaling; the scalings hold on every
   generated instance because a few W·ms never reorder the tenants there, but a tie that
   close would break them.
6. Multiplying every wattage and target by an integer leaves every decision unchanged and
   multiplies every power and energy output. This is exact when each job's active draw
   ``ceil(TDP x permille / 1000)`` is an integer before rounding, that is, when
   ``TDP x permille`` is a multiple of 1,000; otherwise the ceiling does not commute with
   the scaling (see ``test_power_scaling_needs_exact_active_draws``).
7. Renaming tenants without changing their UTF-8 byte order leaves results unchanged.
   Fixed-priority's tiers and the per-event baselines' tenant orders are seeded draws
   keyed by tenant name, so the renamed run reuses the original draws.
8. Adding a tenant with no jobs, whose idle draw is added to every target and whose nodes
   cannot drain, leaves results unchanged at eta = 0. At eta > 0 FairDR's fairness weight
   divides each debt by the mean debt over all configured tenants, so the empty tenant's
   zero debt lowers the mean and changes the weights.
"""

from dataclasses import replace
from decimal import Decimal
from fractions import Fraction

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.attribution import run_attribution
from fairdr.metrics.core import run_metrics
from fairdr.model.inputs import TenantSpec
from fairdr.model.records import (
    CapViolation,
    DirectCharge,
    JobObservation,
    NodeSpec,
    SimRecords,
    TransitionRecord,
)
from fairdr.policies.baselines import DAY_MS, FixedPriority, TenantTier
from fairdr.policies.fairdr import FairDR, FairDRState, TenantDebt
from fairdr.workload.attributes import tenant_tiers
from tests.validation.scenarios import (
    DISPATCHES,
    GPUS_PER_NODE,
    HOUR,
    POLICIES,
    ROOT_SEED,
    SCORING,
    SCORING_ETA_0,
    Shape,
    instances,
    policy,
    with_dispatch,
)

FULL = Shape(periodic=True, drain=True)


def _outputs(sim: engine.Sim) -> tuple[SimRecords, tuple[JobObservation, ...], int]:
    return engine.records(sim), engine.observe_jobs(sim), sim.energy_mj


def _run(
    inputs: EngineInputs, chosen: object
) -> tuple[SimRecords, tuple[JobObservation, ...], int]:
    sim = engine.create_sim(inputs, chosen)  # type: ignore[arg-type]
    return _outputs(engine.run_until(sim, inputs.horizon_ms))


# ------------------------------------------------------------------------- time scaling


def _times(inputs: EngineInputs, k: int) -> EngineInputs:
    jobs = tuple(
        replace(
            job,
            submit_ms=job.submit_ms * k,
            service_ms=job.service_ms * k,
            predicted_service_ms=job.predicted_service_ms * k,
            ckpt_interval_ms=None if job.ckpt_interval_ms is None else job.ckpt_interval_ms * k,
            ckpt_stall_ms=job.ckpt_stall_ms * k,
            restore_ms=job.restore_ms * k,
            scheduler_estimate_ms=_scale(job.scheduler_estimate_ms, k),
        )
        for job in inputs.jobs
    )
    events = tuple(
        replace(e, notice_ms=e.notice_ms * k, start_ms=e.start_ms * k, end_ms=e.end_ms * k)
        for e in inputs.events
    )
    return replace(
        inputs,
        jobs=jobs,
        events=events,
        power=replace(inputs.power, wake_ms=inputs.power.wake_ms * k),
        resume_ramp_ms=inputs.resume_ramp_ms * k,
        horizon_ms=inputs.horizon_ms * k,
    )


def _scoring_times(scoring: FairDRConfig, k: int) -> FairDRConfig:
    return scoring.model_copy(
        update={
            "slowdown_floor_ms": scoring.slowdown_floor_ms * k,
            "lambda_per_gpu_ms": scoring.lambda_per_gpu_ms / k,
        }
    )


def _scale(value: int | None, k: int) -> int | None:
    return None if value is None else value * k


def _transition_times(record: TransitionRecord, k: int) -> TransitionRecord:
    return replace(
        record,
        time_ms=record.time_ms * k,
        progress_before_ms=_scale(record.progress_before_ms, k),
        progress_after_ms=_scale(record.progress_after_ms, k),
        saved_progress_ms=_scale(record.saved_progress_ms, k),
    )


def _charge_times(charge: DirectCharge, k: int) -> DirectCharge:
    return replace(
        charge,
        interval_start_ms=charge.interval_start_ms * k,
        interval_end_ms=charge.interval_end_ms * k,
        duration_ms=charge.duration_ms * k,
        gpu_ms=charge.gpu_ms * k,
    )


def _observation_times(observation: JobObservation, k: int) -> JobObservation:
    return replace(
        observation,
        progress_ms=observation.progress_ms * k,
        executed_ms=observation.executed_ms * k,
        rollback_ms=observation.rollback_ms * k,
        first_start_ms=_scale(observation.first_start_ms, k),
        finish_ms=_scale(observation.finish_ms, k),
        pending_charges=tuple(_charge_times(c, k) for c in observation.pending_charges),
    )


def _same_days(inputs: EngineInputs, k: int) -> bool:
    """Whether consecutive events share a day of the run clock exactly when their scaled
    starts do. HyPP's daily reset clears commitments when an event starts on a new day, and
    the day is a fixed 86,400,000 ms that does not scale with the instance."""
    starts = [e.start_ms for e in sorted(inputs.events, key=lambda e: e.notice_ms)]
    return all(
        (a // DAY_MS == b // DAY_MS) == (a * k // DAY_MS == b * k // DAY_MS)
        for a, b in zip(starts, starts[1:], strict=False)
    )


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(FULL), k=st.sampled_from((2, 5, 10)))
def test_integer_time_scaling(inputs: EngineInputs, name: str, k: int, dispatch: str) -> None:
    inputs = with_dispatch(inputs, dispatch)
    if name == "hypp-daily-reset":
        assume(_same_days(inputs, k))
    scaled = _times(inputs, k)
    log, observed, energy = _run(inputs, policy(name, inputs))
    log_k, observed_k, energy_k = _run(scaled, policy(name, scaled, _scoring_times(SCORING, k), k))
    assert log_k.transitions == tuple(_transition_times(r, k) for r in log.transitions)
    assert log_k.charges == tuple(_charge_times(c, k) for c in log.charges)
    assert log_k.violations == tuple(
        replace(v, start_ms=v.start_ms * k, end_ms=v.end_ms * k, excess_mj=v.excess_mj * k)
        for v in log.violations
    )
    assert observed_k == tuple(_observation_times(o, k) for o in observed)
    assert energy_k == energy * k

    window = 12 * HOUR
    result = run_attribution(inputs, policy(name, inputs), window_ms=window)
    result_k = run_attribution(
        scaled, policy(name, scaled, _scoring_times(SCORING, k), k), window_ms=window * k
    )
    assert [
        (r.attributed_ms * k, r.direct_ms * k, r.indirect_ms * k, r.residual_ms * k)
        for r in result.attributions
    ] == [
        (r.attributed_ms, r.direct_ms, r.indirect_ms, r.residual_ms) for r in result_k.attributions
    ]

    reference = _run(replace(inputs, events=()), policy(name, inputs))[1]
    reference_k = _run(replace(scaled, events=()), policy(name, scaled, k=k))[1]
    metrics = run_metrics(
        inputs.jobs,
        inputs.tenants,
        inputs.events,
        inputs.horizon_ms,
        reference,
        log,
        observed,
        window_ms=window,
    )
    metrics_k = run_metrics(
        scaled.jobs,
        scaled.tenants,
        scaled.events,
        scaled.horizon_ms,
        reference_k,
        log_k,
        observed_k,
        tau_ms=10_000 * k,
        window_ms=window * k,
    )
    assert metrics_k.attributed_slowdown == metrics.attributed_slowdown
    assert metrics_k.bounded_slowdown == metrics.bounded_slowdown
    assert metrics_k.tenant_slowdown == metrics.tenant_slowdown
    assert metrics_k.fair_share_slowdown == metrics.fair_share_slowdown
    assert metrics_k.energy_mj == metrics.energy_mj * k


# ------------------------------------------------------------------------ power scaling


def _watts(inputs: EngineInputs, k: int) -> EngineInputs:
    power = inputs.power
    return replace(
        inputs,
        power=replace(
            power,
            gpu_tdp_w=power.gpu_tdp_w * k,
            bare_idle_w=power.bare_idle_w * k,
            allocated_idle_w=power.allocated_idle_w * k,
            host_w=power.host_w * k,
            waking_node_w=power.waking_node_w * k,
        ),
        events=tuple(replace(e, target_w=e.target_w * k) for e in inputs.events),
    )


def _transition_watts(record: TransitionRecord, k: int) -> TransitionRecord:
    return replace(
        record,
        power_before_w=record.power_before_w * k,
        power_after_w=record.power_after_w * k,
        cap_w=_scale(record.cap_w, k),
    )


def _violation_watts(violation: CapViolation, k: int) -> CapViolation:
    return replace(
        violation,
        target_w=violation.target_w * k,
        max_actual_w=violation.max_actual_w * k,
        max_excess_w=violation.max_excess_w * k,
        excess_mj=violation.excess_mj * k,
    )


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(replace(FULL, permille_step=10)), k=st.sampled_from((2, 3, 7)))
def test_integer_power_scaling(inputs: EngineInputs, name: str, k: int, dispatch: str) -> None:
    inputs = with_dispatch(inputs, dispatch)
    scaled = _watts(inputs, k)
    log, observed, energy = _run(inputs, policy(name, inputs))
    log_k, observed_k, energy_k = _run(scaled, policy(name, scaled))
    assert log_k.transitions == tuple(_transition_watts(r, k) for r in log.transitions)
    assert log_k.charges == log.charges
    assert log_k.violations == tuple(_violation_watts(v, k) for v in log.violations)
    assert observed_k == observed
    assert energy_k == energy * k


def test_power_scaling_needs_exact_active_draws() -> None:
    """The engine rounds a job's active draw up to whole watts: 300 W x 875 permille is
    262.5 W, drawn as 263 W, but tripled it is 787.5 W drawn as 788 W, not 789 W. Draws then
    stop being proportional and a cap between them can decide differently."""
    assert (300 * 875 + 999) // 1000 == 263
    assert (900 * 875 + 999) // 1000 == 788 != 3 * 263


# ---------------------------------------------------------------------------- relabeling

RENAMES = {"A": "Alpha", "B": "Beta", "C": "Gamma"}
"""Alpha < Beta < Gamma in UTF-8 bytes, as A < B < C."""


def _relabel(inputs: EngineInputs) -> EngineInputs:
    return replace(
        inputs,
        jobs=tuple(replace(job, tenant=RENAMES[job.tenant]) for job in inputs.jobs),
        tenants=tuple(replace(t, tenant=RENAMES[t.tenant]) for t in inputs.tenants),
        nodes=tuple(replace(n, tenant=RENAMES[n.tenant]) for n in inputs.nodes),
    )


ORDERED_BY_NAME = ("per-event-proportional", "equal-cap", "random-victim")
"""Policies whose per-event tenant orders are seeded draws keyed by tenant name. Renaming
a tenant draws a different order by design, so these policies are exempt from the plain
relabeling: their relabeled run reuses each event's original order under the new names,
and everything else must still be invariant. Fixed-priority's tiers are handled the same
way."""


def _renamed_policy(name: str, inputs: EngineInputs) -> object:
    """The relabeled run's policy. Fixed-priority keeps each tenant's original tier and the
    per-event baselines each event's original order; both are otherwise drawn from the
    tenants' names."""
    renamed = _relabel(inputs)
    if name == "fixed-priority":
        tiers = tenant_tiers(ROOT_SEED, (t.tenant for t in inputs.tenants))
        return FixedPriority(tuple(TenantTier(RENAMES[t.tenant], t.tier) for t in tiers))
    if name in ORDERED_BY_NAME:
        original = policy(name, inputs)
        orders = tuple(
            replace(order, tenants=tuple(RENAMES[t] for t in order.tenants))
            for order in original.event_orders
        )
        return replace(original, event_orders=orders)
    return policy(name, renamed)


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", POLICIES)
@given(inputs=instances(FULL))
def test_relabeling_tenants_in_byte_order_changes_nothing(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    log, observed, energy = _run(inputs, policy(name, inputs))
    renamed = _relabel(inputs)
    log_r, observed_r, energy_r = _run(renamed, _renamed_policy(name, inputs))

    def rename(value: str | None) -> str | None:
        return None if value is None else RENAMES[value]

    assert log_r.transitions == tuple(replace(r, tenant=rename(r.tenant)) for r in log.transitions)
    assert log_r.charges == tuple(replace(c, tenant=RENAMES[c.tenant]) for c in log.charges)
    assert log_r.violations == log.violations
    assert observed_r == tuple(
        replace(
            o,
            tenant=RENAMES[o.tenant],
            pending_charges=tuple(replace(c, tenant=RENAMES[c.tenant]) for c in o.pending_charges),
        )
        for o in observed
    )
    assert energy_r == energy


# --------------------------------------------------------------------------- empty tenant

EMPTY = "Bz"
"""Sorts between B and C, so it also shifts every later tenant's position."""


def _with_empty_tenant(inputs: EngineInputs) -> tuple[EngineInputs, int]:
    node_id = max(node.node_id for node in inputs.nodes) + 1
    idle = inputs.power.host_w + GPUS_PER_NODE * inputs.power.bare_idle_w
    tenants = sorted(
        (*inputs.tenants, TenantSpec(EMPTY, GPUS_PER_NODE, (node_id,))),
        key=lambda tenant: tenant.tenant.encode("utf-8"),
    )
    return (
        replace(
            inputs,
            tenants=tuple(tenants),
            nodes=(*inputs.nodes, NodeSpec(node_id, EMPTY, GPUS_PER_NODE)),
            events=tuple(replace(e, target_w=e.target_w + idle) for e in inputs.events),
        ),
        idle,
    )


EMPTY_INVARIANT = tuple(POLICIES)


@pytest.mark.parametrize("dispatch", DISPATCHES)
@pytest.mark.parametrize("name", EMPTY_INVARIANT)
@given(inputs=instances(Shape(periodic=True)))
def test_an_empty_tenant_changes_nothing_at_eta_zero(
    inputs: EngineInputs, name: str, dispatch: str
) -> None:
    inputs = with_dispatch(inputs, dispatch)
    log, observed, energy = _run(inputs, policy(name, inputs, SCORING_ETA_0))
    wider, idle = _with_empty_tenant(inputs)
    chosen = policy(name, wider, SCORING_ETA_0)
    if name == "fixed-priority":
        tiers = {t.tenant: t.tier for t in tenant_tiers(0, (t.tenant for t in inputs.tenants))}
        chosen = FixedPriority(
            tuple(
                TenantTier(t.tenant, tiers.get(t.tenant, 0))
                for t in sorted(wider.tenants, key=lambda t: t.tenant.encode("utf-8"))
            )
        )
    log_e, observed_e, energy_e = _run(wider, chosen)
    assert log_e.transitions == tuple(
        replace(
            r,
            power_before_w=r.power_before_w + idle,
            power_after_w=r.power_after_w + idle,
            cap_w=None if r.cap_w is None else r.cap_w + idle,
        )
        for r in log.transitions
    )
    assert log_e.charges == log.charges
    assert log_e.violations == tuple(
        replace(v, target_w=v.target_w + idle, max_actual_w=v.max_actual_w + idle)
        for v in log.violations
    )
    assert observed_e == observed
    assert energy_e == energy + idle * inputs.horizon_ms


def test_an_empty_tenant_lowers_fairdr_mean_debt_at_positive_eta() -> None:
    """Weights are (1 + D_u / mean D)^eta with the mean over every configured tenant."""
    chosen = FairDR(SCORING.model_copy(update={"eta": Decimal(1)}))
    debts = (TenantDebt("A", 8, 8_000), TenantDebt("B", 8, 0))
    two = chosen._weights(FairDRState(debts, None, (), False))
    three = chosen._weights(FairDRState((*debts, TenantDebt("Bz", 8, 0)), None, (), False))
    # Mean debt 500 ms against 1000/3 ms: A's weight rises from 3 to 4, B's stays 1.
    assert (two["A"], two["B"]) == (Decimal(3), Decimal(1))
    assert (three["A"], three["B"], three["Bz"]) == (Decimal(4), Decimal(1), Decimal(1))
    assert Fraction(int(three["A"]), int(three["B"])) != Fraction(int(two["A"]), int(two["B"]))
