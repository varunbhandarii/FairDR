"""Deterministic job and tenant attributes drawn from the keyed streams of ``fairdr.rng``."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

from fairdr.config import WorkloadConfig
from fairdr.policies.baselines import EventOrder, TenantTier
from fairdr.rng import DrawKey, generator, job_entity_id, uniform_int

ACTIVE_POWER_STREAM = "attr.active_power_permille"
TENANT_TIER_STREAM = "baseline.tenant_tier"
EVENT_ORDER_STREAM = "baseline.event_tenant_order"
PREDICTION_STREAM = "pred.z"
EARLY_TERMINATION_STREAM = "pred.early"
MIXTURE_STREAM = "pred.mix"
HEAVY_TAIL_ERROR = Decimal("1.50")
LIGHT_TAIL_ERROR = Decimal("0.25")
EARLY_TERMINATION_STATES = frozenset({"CANCELLED", "FAILED"})


def job_power_permille(job_id: int, root_seed: int, source_cluster: str = "venus") -> int:
    """Active power as permille of TDP, uniform on [700, 870], keyed by the job."""
    key = DrawKey(root_seed, ACTIVE_POWER_STREAM, job_entity_id(source_cluster, job_id))
    return uniform_int(key, 700, 870)


def tenant_priority(tenant: str, root_seed: int) -> int:
    """One priority tier per tenant, uniform on [0, 2], keyed by the tenant name."""
    return uniform_int(DrawKey(root_seed, TENANT_TIER_STREAM, tenant), 0, 2)


def tenant_tiers(root_seed: int, tenants: Iterable[str]) -> tuple[TenantTier, ...]:
    """Every tenant's tier, ordered by tenant UTF-8 bytes, as fixed-priority expects."""
    names = sorted(set(tenants), key=lambda tenant: tenant.encode("utf-8"))
    return tuple(TenantTier(tenant, tenant_priority(tenant, root_seed)) for tenant in names)


def event_order_key(tenant: str, event_id: int, root_seed: int) -> int:
    """A tenant's 64-bit sort key for one event, keyed by the tenant with the event ID as
    the draw index."""
    return uniform_int(DrawKey(root_seed, EVENT_ORDER_STREAM, tenant, event_id), 0, 2**64 - 1)


def event_tenant_orders(
    root_seed: int, tenants: Iterable[str], event_ids: Iterable[int]
) -> tuple[EventOrder, ...]:
    """Each event's seeded tenant order: ascending key, then tenant UTF-8 bytes. Events are
    listed once each in increasing ID, as the per-event baselines expect."""
    names = sorted(set(tenants), key=lambda tenant: tenant.encode("utf-8"))
    return tuple(
        EventOrder(
            event_id,
            tuple(
                sorted(
                    names,
                    key=lambda tenant: (
                        event_order_key(tenant, event_id, root_seed),
                        tenant.encode("utf-8"),
                    ),
                )
            ),
        )
        for event_id in sorted(set(event_ids))
    )


def predicted_service_ms(
    job_id: int,
    service_ms: int,
    root_seed: int,
    relative_error: Decimal,
    source_cluster: str = "venus",
) -> int:
    """Log-normal prediction with relative RMSE ``relative_error`` from one shared normal.

    Every error level reuses the job's single ``pred.z`` draw, so levels are common random
    numbers; zero error returns the true service.
    """
    if relative_error < 0:
        raise ValueError("relative_error must be nonnegative")
    if relative_error == 0:
        return service_ms
    key = DrawKey(root_seed, PREDICTION_STREAM, job_entity_id(source_cluster, job_id))
    z = float(generator(key).standard_normal())
    sigma = math.sqrt(math.log(1 + float(relative_error) ** 2))
    return max(1, round(service_ms * math.exp(-(sigma**2) / 2 + sigma * z)))


def early_termination_fraction(job_id: int, root_seed: int, source_cluster: str = "venus") -> float:
    """Share of its true work an early-ended job would have needed, uniform on [0.05, 1)."""
    key = DrawKey(root_seed, EARLY_TERMINATION_STREAM, job_entity_id(source_cluster, job_id))
    return float(generator(key).uniform(0.05, 1.0))


def scenario_predicted_service_ms(
    job_id: int,
    service_ms: int,
    root_seed: int,
    workload: WorkloadConfig,
    state: str = "COMPLETED",
    source_cluster: str = "venus",
) -> int:
    """Materialize one job's prediction for a workload scenario from keyed streams.

    With early termination, a CANCELLED or FAILED job's prediction is its true service
    divided by its ``pred.early`` fraction, with no log-normal error on top. Otherwise the
    heavy-tail mixture picks 1.50 or 0.25 relative error per job from ``pred.mix``, or the
    configured level applies; every level reuses the job's single ``pred.z`` normal.
    """
    if service_ms <= 0:
        raise ValueError("service_ms must be positive")
    if workload.early_termination and state.upper() in EARLY_TERMINATION_STATES:
        fraction = early_termination_fraction(job_id, root_seed, source_cluster)
        return max(1, round(service_ms / fraction))
    if workload.heavy_tail:
        key = DrawKey(root_seed, MIXTURE_STREAM, job_entity_id(source_cluster, job_id))
        heavy = uniform_int(key, 0, 9999) < 500
        relative_error = HEAVY_TAIL_ERROR if heavy else LIGHT_TAIL_ERROR
    else:
        relative_error = workload.prediction_error
    return predicted_service_ms(job_id, service_ms, root_seed, relative_error, source_cluster)


@dataclass(frozen=True, slots=True)
class PredictionAccuracy:
    """How far predictions are from true service, as relative error (predicted - true) / true.

    ``relative_rmse`` is a correctly rounded float, identical on every platform;
    ``within_100_percent`` is the exact share of jobs whose relative error is at most 1.
    """

    jobs: int
    relative_rmse: float
    within_100_percent: Fraction


def prediction_accuracy(true_and_predicted: Iterable[tuple[int, int]]) -> PredictionAccuracy:
    """Accuracy over (true service, prediction) pairs in integer milliseconds."""
    pairs = list(true_and_predicted)
    if not pairs or any(
        type(true) is not int or type(predicted) is not int or true <= 0
        for true, predicted in pairs
    ):
        raise ValueError("Require integer pairs with positive true service")
    errors = [(predicted - true) / true for true, predicted in pairs]
    return PredictionAccuracy(
        len(pairs),
        math.sqrt(math.fsum(error * error for error in errors) / len(pairs)),
        Fraction(sum(abs(predicted - true) <= true for true, predicted in pairs), len(pairs)),
    )
