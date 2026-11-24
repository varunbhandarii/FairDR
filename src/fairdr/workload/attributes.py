"""Deterministic job and tenant attributes drawn from the keyed streams of ``fairdr.rng``."""

import math
from collections.abc import Iterable
from decimal import Decimal

from fairdr.policies.baselines import TenantTier
from fairdr.rng import DrawKey, generator, job_entity_id, uniform_int

ACTIVE_POWER_STREAM = "attr.active_power_permille"
TENANT_TIER_STREAM = "baseline.tenant_tier"
PREDICTION_STREAM = "pred.z"
EARLY_TERMINATION_STREAM = "pred.early"
MIXTURE_STREAM = "pred.mix"
PREDICTION_LEVELS = (0, 10, 25, 50, 100)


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


def scenario_predicted_service_ms(
    job_id: int,
    service_ms: int,
    root_seed: int,
    error_percent: int,
    state: str = "COMPLETED",
    source_cluster: str = "venus",
    *,
    heavy_tail: bool = False,
    early_termination: bool = False,
) -> int:
    """Materialize one job's prediction for a scenario from independent keyed streams.

    The early-termination scenario models CANCELLED/FAILED jobs with true
    service divided by a uniform fraction; it does not compound lognormal error.
    """
    if error_percent not in PREDICTION_LEVELS:
        raise ValueError("error_percent must be one of 0, 10, 25, 50, 100")
    if service_ms <= 0:
        raise ValueError("service_ms must be positive")
    entity = job_entity_id(source_cluster, job_id)
    if early_termination and state.upper() in {"CANCELLED", "FAILED"}:
        key = DrawKey(root_seed, EARLY_TERMINATION_STREAM, entity)
        fraction = float(generator(key).uniform(0.05, 1.0))
        return max(1, round(service_ms / fraction))
    if heavy_tail:
        draw = uniform_int(DrawKey(root_seed, MIXTURE_STREAM, entity), 0, 9999)
        relative_error = Decimal("1.50") if draw < 500 else Decimal("0.25")
    else:
        relative_error = Decimal(error_percent) / 100
    return predicted_service_ms(job_id, service_ms, root_seed, relative_error, source_cluster)


def within_100_percent_share(actual_and_predicted: Iterable[tuple[int, int]]) -> float:
    """Fraction with absolute relative error <= 100%, excluding no observations."""
    pairs = list(actual_and_predicted)
    if not pairs or any(actual <= 0 for actual, _ in pairs):
        raise ValueError("Require nonempty pairs with positive actual durations")
    return sum(abs(predicted - actual) <= actual for actual, predicted in pairs) / len(pairs)
