"""Deterministic Phase 2 job attributes derived from stable entity keys."""

from fairdr.rng import DrawKey, job_entity_id, uniform_int


def tenant_priority(tenant: str, root_seed: int) -> int:
    """One reproducible priority tier per tenant, in [0, 2]."""
    return uniform_int(DrawKey(root_seed, "tenant_tier", tenant), 0, 2)


def job_power_permille(job_id: int, root_seed: int, source_cluster: str = "venus") -> int:
    """Stable active-power fraction in [700, 870] permille."""
    return uniform_int(
        DrawKey(root_seed, "job_power", job_entity_id(source_cluster, job_id)), 700, 870
    )
