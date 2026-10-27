"""Deterministic job and tenant attributes drawn from the keyed streams of ``fairdr.rng``."""

import math
from collections.abc import Iterable
from decimal import Decimal

from fairdr.policies.baselines import TenantTier
from fairdr.rng import DrawKey, generator, job_entity_id, uniform_int

ACTIVE_POWER_STREAM = "attr.active_power_permille"
TENANT_TIER_STREAM = "baseline.tenant_tier"
PREDICTION_STREAM = "pred.z"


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
