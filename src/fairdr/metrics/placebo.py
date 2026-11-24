"""Placebo floors, exact permutation levels and the indirect-harm gate.

For event ``e`` and tenant ``u``, ``I(u,e)`` sums ``g_j * I(j,e)`` over the tenant's jobs.
Each placebo branch held one of the tenant's jobs for a short time and gives a statistic
``Pi`` in the same GPU-ms currency. With ``m`` placebo statistics and
``c = #{k : |Pi_k| >= |I|}`` (ties count against the observed value):

- the floor is ``F = max |Pi_k|``;
- the exact p-value is ``p = (1 + c) / (m + 1)``, never below ``1 / (m + 1)``;
- the percentile rank is ``(m + 1 - c) / (m + 1)``, uniform on ``{1/(m+1), ..., 1}``
  under exchangeability, so it can be averaged across events;
- the pair is testable only with at least ``K`` placebos, and its indirect harm is gated
  in only if it is testable and ``|I| > F``, which is then a one-sided ``1/(K+1)`` level.

Direct harm is never gated: ``A*(j,e) = Ddir(j,e) + G(u,e) * I(j,e)``.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.metrics.api import AttributionRecord, PlaceboRecord
from fairdr.model.inputs import JobSpec, TenantSpec

PLACEBO_K = 19
"""Placebos needed for an exact one-sided 5 percent level, ``1 / (K + 1)``."""
HOLD_MS = 1_000
"""Length of every diagnostic execution hold."""
HOLD_OFFSET_STEP_MS = 300_000
"""Hold start offsets are multiples of 5 minutes after the notice."""
HOLD_OFFSET_MAX_MS = 5_400_000
"""The latest hold start offset, 90 minutes after the notice."""


@dataclass(frozen=True, slots=True)
class TenantTest:
    """The placebo test of one tenant's indirect harm at one event.

    ``floor_gpu_ms``, ``p_value`` and ``percentile_rank`` are ``None`` without placebos.
    """

    event_id: int
    tenant: str
    indirect_gpu_ms: int
    placebo_count: int
    floor_gpu_ms: int | None
    p_value: Fraction | None
    percentile_rank: Fraction | None
    testable: bool
    gated_in: bool


def _tenants(tenants: Sequence[TenantSpec]) -> tuple[str, ...]:
    names = tuple(sorted((tenant.tenant for tenant in tenants), key=lambda name: name.encode()))
    if len(set(names)) != len(names):
        raise ValueError("Tenant names must be unique")
    return names


def _jobs(jobs: Sequence[JobSpec]) -> dict[int, JobSpec]:
    specs = {job.job_id: job for job in jobs}
    if len(specs) != len(jobs):
        raise ValueError("Job IDs must be unique")
    return specs


def _attributions(
    attributions: Iterable[AttributionRecord], specs: Mapping[int, JobSpec]
) -> dict[tuple[int, int], AttributionRecord]:
    rows: dict[tuple[int, int], AttributionRecord] = {}
    for record in attributions:
        job = specs.get(record.job_id)
        if job is None or job.tenant != record.tenant:
            raise ValueError(f"Attribution row names an unknown job {record.job_id}")
        if record.indirect_ms != record.attributed_ms - record.direct_ms:
            raise ValueError(f"Attribution row for job {record.job_id} does not add up")
        key = (record.event_id, record.job_id)
        if key in rows:
            raise ValueError(f"Repeated attribution row for event {key[0]}, job {key[1]}")
        rows[key] = record
    return rows


def tenant_tests(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    event_ids: Sequence[int],
    attributions: Iterable[AttributionRecord],
    placebos: Iterable[PlaceboRecord],
    *,
    k: int = PLACEBO_K,
) -> tuple[TenantTest, ...]:
    """One test per (event, configured tenant), in event-ID then tenant UTF-8 order."""
    if type(k) is not int or k < 1:
        raise ValueError("The placebo count K must be a positive integer")
    specs = _jobs(jobs)
    names = _tenants(tenants)
    events = tuple(sorted(set(event_ids)))
    if len(events) != len(event_ids):
        raise ValueError("Event IDs must be unique")
    indirect = {(event_id, name): 0 for event_id in events for name in names}
    for record in _attributions(attributions, specs).values():
        if record.event_id not in events:
            raise ValueError(f"Attribution row names unknown event {record.event_id}")
        indirect[(record.event_id, record.tenant)] += specs[record.job_id].gpus * record.indirect_ms
    statistics: dict[tuple[int, str], list[int]] = {key: [] for key in indirect}
    branches: set[tuple[int, str, int]] = set()
    for placebo in placebos:
        key = (placebo.event_id, placebo.tenant)
        if key not in statistics:
            raise ValueError(f"Placebo names unknown event or tenant {key}")
        held = specs.get(placebo.held_job_id)
        if held is None or held.tenant != placebo.tenant:
            raise ValueError(f"Placebo holds job {placebo.held_job_id} of another tenant")
        branch = (placebo.event_id, placebo.tenant, placebo.branch)
        if branch in branches:
            raise ValueError(f"Repeated placebo branch {branch}")
        branches.add(branch)
        statistics[key].append(placebo.statistic_gpu_ms)
    result: list[TenantTest] = []
    for (event_id, name), observed in indirect.items():
        values = [abs(value) for value in statistics[(event_id, name)]]
        m = len(values)
        testable = m >= k
        if m:
            at_least = sum(1 for value in values if value >= abs(observed))
            floor = max(values)
            p_value = Fraction(1 + at_least, m + 1)
            rank = Fraction(m + 1 - at_least, m + 1)
        else:
            floor, p_value, rank = None, None, None
        result.append(
            TenantTest(
                event_id=event_id,
                tenant=name,
                indirect_gpu_ms=observed,
                placebo_count=m,
                floor_gpu_ms=floor,
                p_value=p_value,
                percentile_rank=rank,
                testable=testable,
                gated_in=testable and floor is not None and abs(observed) > floor,
            )
        )
    return tuple(result)


def gated_delay_ms(
    jobs: Sequence[JobSpec],
    attributions: Iterable[AttributionRecord],
    tests: Iterable[TenantTest],
) -> dict[int, int]:
    """Per job, ``sum over e of A*(j,e) = Ddir(j,e) + G(u,e) * I(j,e)``; 0 without rows."""
    specs = _jobs(jobs)
    gates = {(test.event_id, test.tenant): test.gated_in for test in tests}
    totals = dict.fromkeys(sorted(specs), 0)
    for (event_id, job_id), record in sorted(_attributions(attributions, specs).items()):
        gate = gates.get((event_id, record.tenant))
        if gate is None:
            raise ValueError(f"No placebo test for event {event_id}, tenant {record.tenant}")
        totals[job_id] += record.direct_ms + (record.indirect_ms if gate else 0)
    return totals


@dataclass(frozen=True, slots=True)
class PooledRank:
    """A tenant's mean percentile rank over the events where it had placebos.

    ``null_mean`` is the same average of ``(m + 2) / (2 (m + 1))``, the expected rank
    under exchangeability, so the two are directly comparable.
    """

    tenant: str
    events: int
    mean_rank: Fraction | None
    null_mean: Fraction | None


def pooled_ranks(tests: Sequence[TenantTest]) -> tuple[PooledRank, ...]:
    """Pool each tenant's percentile ranks across events, in tenant UTF-8 order."""
    by_tenant: dict[str, list[TenantTest]] = {}
    for test in tests:
        by_tenant.setdefault(test.tenant, []).append(test)
    result: list[PooledRank] = []
    for name in sorted(by_tenant, key=lambda value: value.encode()):
        ranked = [test for test in by_tenant[name] if test.percentile_rank is not None]
        if not ranked:
            result.append(PooledRank(name, 0, None, None))
            continue
        ranks = [test.percentile_rank for test in ranked if test.percentile_rank is not None]
        nulls = [Fraction(test.placebo_count + 2, 2 * (test.placebo_count + 1)) for test in ranked]
        result.append(
            PooledRank(
                name,
                len(ranked),
                sum(ranks, Fraction(0)) / len(ranks),
                sum(nulls, Fraction(0)) / len(nulls),
            )
        )
    return tuple(result)


def gated_out_share(tests: Sequence[TenantTest]) -> Fraction | None:
    """The share of (tenant, event) pairs with nonzero indirect harm that were gated out."""
    harmed = [test for test in tests if test.indirect_gpu_ms != 0]
    if not harmed:
        return None
    return Fraction(sum(1 for test in harmed if not test.gated_in), len(harmed))
