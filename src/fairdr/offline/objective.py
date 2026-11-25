"""The offline references' objective: lexicographic min-max of tenant slowdown ``x_u``.

``x_u`` is the mean over the tenant's exposure jobs of ``delay_j / max(R_j, tau)``, as in
the metrics specification (section 6); it is 0 for an empty exposure set. Two delays are
used: the ungated per-event forked sum ``Ddir + R + I`` and the global difference against
the zero-event reference. A vector of ``x_u`` is ranked by its values sorted in descending
order, compared lexicographically: the worst tenant first (M1), then the next.
"""

from collections.abc import Collection, Iterable, Mapping, Sequence
from fractions import Fraction

from fairdr.metrics.api import AttributionRecord
from fairdr.metrics.core import TAU_MS, isolated_runtime_ms
from fairdr.model.inputs import JobSpec, TenantSpec

type TenantValues = tuple[tuple[str, Fraction], ...]
"""``(tenant, x_u)`` for every configured tenant, in UTF-8 byte order."""


def tenant_slowdowns(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    exposure: Collection[int],
    delay_ms: Mapping[int, int],
    *,
    tau_ms: int = TAU_MS,
) -> TenantValues:
    """``x_u`` per tenant; a job without a delay entry has delay 0."""
    names = sorted((tenant.tenant for tenant in tenants), key=lambda name: name.encode())
    totals = dict.fromkeys(names, Fraction(0))
    counts = dict.fromkeys(names, 0)
    for job in jobs:
        if job.job_id not in exposure:
            continue
        if job.tenant not in totals:
            raise ValueError(f"Job {job.job_id} names an unknown tenant")
        totals[job.tenant] += Fraction(
            delay_ms.get(job.job_id, 0), max(isolated_runtime_ms(job), tau_ms)
        )
        counts[job.tenant] += 1
    return tuple(
        (name, totals[name] / counts[name] if counts[name] else Fraction(0)) for name in names
    )


def ungated_delay_ms(records: Iterable[AttributionRecord]) -> dict[int, int]:
    """Per job, ``sum over e of Ddir + R + I = A + R``: the headline with every gate open."""
    totals: dict[int, int] = {}
    for record in records:
        totals[record.job_id] = (
            totals.get(record.job_id, 0) + record.attributed_ms + record.residual_ms
        )
    return totals


def ranking_key(values: TenantValues) -> tuple[Fraction, ...]:
    """The values sorted in descending order: smaller is better, compared lexicographically."""
    return tuple(sorted((value for _, value in values), reverse=True))


def worst(values: TenantValues) -> Fraction:
    """M1: the largest ``x_u``."""
    return max(value for _, value in values)


def dominates(left: TenantValues, right: TenantValues) -> bool:
    """True when ``left`` is no worse for every tenant and better for one."""
    pairs = [(a, b) for (_, a), (_, b) in zip(left, right, strict=True)]
    return all(a <= b for a, b in pairs) and any(a < b for a, b in pairs)
