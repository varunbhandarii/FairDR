"""Placebo floors, exact permutation levels and the indirect-harm gate.

For event ``e`` and tenant ``u``, ``I(u,e)`` sums ``g_j * I(j,e)`` over the tenant's jobs.
Each placebo held one of the tenant's jobs for ``HOLD_MS`` from its own start offset
after the notice and gives a statistic ``Pi`` in the same GPU-ms currency. A placebo is a
distinct (held job, offset) pair: offsets lie on the 5-minute grid from 0 to 90 minutes,
and each hold ends by the window end. With ``m`` distinct placebos and
``c = #{k : |Pi_k| >= |I|}`` (ties count against the observed value):

- the floor is ``F = max |Pi_k|``;
- the exact p-value is ``p = (1 + c) / (m + 1)``, never below ``1 / (m + 1)``;
- the percentile rank is ``(m + 1 - c) / (m + 1)``, uniform on ``{1/(m+1), ..., 1}``
  under exchangeability, so it can be averaged across events;
- the pair is testable only with at least ``K`` placebos, and its indirect harm is gated
  in only if it is testable and ``|I| > F``, which is then a one-sided ``1/(K+1)`` level.

The shaken-pair gate is the default. Each of up to ``K`` shakes holds one job per tenant
for ``SHAKE_MS`` identically in a curtailed fork (event kept) and in a counterfactual fork
and gives the tenant's indirect harm ``I_k`` between them. With ``m`` shakes and ``c`` of
them sharing the sign of ``I(u,e)``, the exact two-sided sign-test p-value is
``min(1, 2 P(Bin(m, 1/2) >= c))``; ``I(u,e)`` is gated in when it is nonzero and that
p-value is at most ``SIGN_LEVEL``: 15 of 19 shakes, p = 0.019. A pair is testable when
``m`` allows such a p-value at all (``m >= 6``). The floor gate stays as a diagnostic.

Direct harm and the residual are never gated: ``A*(j,e) = Ddir + R + G(u,e) * I``.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.metrics.api import AttributionRecord, PlaceboRecord, ShakeRecord
from fairdr.metrics.attribution import Window
from fairdr.model.inputs import JobSpec, TenantSpec

PLACEBO_K = 19
"""Placebos needed for an exact one-sided 5 percent level, ``1 / (K + 1)``."""
HOLD_MS = 1_000
"""Length of every diagnostic execution hold."""
HOLD_OFFSET_STEP_MS = 300_000
"""Hold start offsets are multiples of 5 minutes after the notice."""
HOLD_OFFSET_MAX_MS = 5_400_000
"""The latest hold start offset, 90 minutes after the notice."""
SHAKE_K = 19
"""Shaken pairs per event and tenant."""
SHAKE_MS = 60_000
"""Length of every shake's execution hold."""
SIGN_LEVEL = Fraction(1, 20)
"""Two-sided level of the shaken-pair sign test."""
INPUT_SHAKE = -1
"""``held_job_id`` of an input shake (arrival jitter), which holds no job."""
GATES = ("shaken", "floor")
"""The shaken-pair gate (default) and the 1 s placebo floor gate."""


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
        if record.residual_ms < 0:
            raise ValueError(f"Attribution row for job {record.job_id} has a negative residual")
        key = (record.event_id, record.job_id)
        if key in rows:
            raise ValueError(f"Repeated attribution row for event {key[0]}, job {key[1]}")
        rows[key] = record
    return rows


def _check_offset(placebo: PlaceboRecord, window: Window) -> None:
    """A hold starts on the 5-minute grid within 90 minutes and ends by the window end."""
    offset = placebo.hold_offset_ms
    where = f"event {placebo.event_id}, job {placebo.held_job_id}"
    if type(offset) is not int or offset < 0:
        raise ValueError(f"Placebo hold offset must be a nonnegative integer ({where})")
    if offset % HOLD_OFFSET_STEP_MS or offset > HOLD_OFFSET_MAX_MS:
        raise ValueError(f"Placebo hold offset {offset} is off the 0-90 minute grid ({where})")
    if offset + HOLD_MS > window.end_ms - window.cut_ms:
        raise ValueError(f"Placebo hold at offset {offset} ends after the window ({where})")


def tenant_tests(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    windows: Sequence[Window],
    attributions: Iterable[AttributionRecord],
    placebos: Iterable[PlaceboRecord],
    *,
    k: int = PLACEBO_K,
) -> tuple[TenantTest, ...]:
    """One test per (event, configured tenant), in event-ID then tenant UTF-8 order.

    ``windows`` are the events' attribution windows. Each placebo must be a distinct
    (held job, offset) pair of its event and tenant with a valid offset (module docstring);
    ``m`` is the number of those pairs.
    """
    if type(k) is not int or k < 1:
        raise ValueError("The placebo count K must be a positive integer")
    specs = _jobs(jobs)
    names = _tenants(tenants)
    by_event = {window.event_id: window for window in windows}
    if len(by_event) != len(windows):
        raise ValueError("Event IDs must be unique")
    events = tuple(sorted(by_event))
    indirect = {(event_id, name): 0 for event_id in events for name in names}
    for record in _attributions(attributions, specs).values():
        window = by_event.get(record.event_id)
        if window is None:
            raise ValueError(f"Attribution row names unknown event {record.event_id}")
        if record.window_end_ms != window.end_ms:
            raise ValueError(f"Attribution row for event {record.event_id} has another window")
        indirect[(record.event_id, record.tenant)] += specs[record.job_id].gpus * record.indirect_ms
    statistics: dict[tuple[int, str], dict[tuple[int, int], int]] = {key: {} for key in indirect}
    branches: set[tuple[int, str, int]] = set()
    for placebo in placebos:
        key = (placebo.event_id, placebo.tenant)
        if key not in statistics:
            raise ValueError(f"Placebo names unknown event or tenant {key}")
        held = specs.get(placebo.held_job_id)
        if held is None or held.tenant != placebo.tenant:
            raise ValueError(f"Placebo holds job {placebo.held_job_id} of another tenant")
        if type(placebo.statistic_gpu_ms) is not int:
            raise ValueError(f"Placebo statistic must be integer GPU-ms {key}")
        _check_offset(placebo, by_event[placebo.event_id])
        branch = (placebo.event_id, placebo.tenant, placebo.branch)
        if branch in branches:
            raise ValueError(f"Repeated placebo branch {branch}")
        branches.add(branch)
        pair = (placebo.held_job_id, placebo.hold_offset_ms)
        if pair in statistics[key]:
            raise ValueError(f"Repeated placebo pair (job, offset) {pair} for {key}")
        statistics[key][pair] = placebo.statistic_gpu_ms
    result: list[TenantTest] = []
    for (event_id, name), observed in indirect.items():
        values = [abs(value) for value in statistics[(event_id, name)].values()]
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
    tests: Iterable["TenantTest | ShakenTest"],
) -> dict[int, int]:
    """Per job, ``sum over e of A*(j,e) = Ddir + R + G(u,e) * I``; 0 without rows."""
    specs = _jobs(jobs)
    gates = {(test.event_id, test.tenant): test.gated_in for test in tests}
    totals = dict.fromkeys(sorted(specs), 0)
    for (event_id, job_id), record in sorted(_attributions(attributions, specs).items()):
        gate = gates.get((event_id, record.tenant))
        if gate is None:
            raise ValueError(f"No placebo test for event {event_id}, tenant {record.tenant}")
        totals[job_id] += (
            record.direct_ms + record.residual_ms + (record.indirect_ms if gate else 0)
        )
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


def gated_out_share(tests: Sequence["TenantTest | ShakenTest"]) -> Fraction | None:
    """The share of (tenant, event) pairs with nonzero indirect harm that were gated out."""
    harmed = [test for test in tests if test.indirect_gpu_ms != 0]
    if not harmed:
        return None
    return Fraction(sum(1 for test in harmed if not test.gated_in), len(harmed))


@dataclass(frozen=True, slots=True)
class ShakenTest:
    """The shaken-pair sign test of one tenant's indirect harm at one event.

    ``same_sign`` counts the shakes whose ``I_k`` has the sign of ``I`` (0 counts as its
    own sign). ``p_value`` is ``None`` when ``I`` is 0 or there are no shakes.
    """

    event_id: int
    tenant: str
    indirect_gpu_ms: int
    shake_count: int
    same_sign: int
    p_value: Fraction | None
    testable: bool
    gated_in: bool


def sign_test_p(same: int, count: int) -> Fraction:
    """Exact two-sided sign-test p-value: ``min(1, 2 P(Bin(count, 1/2) >= same))``."""
    if not 0 <= same <= count:
        raise ValueError("Need 0 <= same <= count")
    tail = sum(math.comb(count, k) for k in range(same, count + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**count))


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def shaken_tests(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    windows: Sequence[Window],
    attributions: Iterable[AttributionRecord],
    shakes: Iterable[ShakeRecord],
    *,
    level: Fraction = SIGN_LEVEL,
) -> tuple[ShakenTest, ...]:
    """One shaken-pair test per (event, configured tenant), in event-ID then tenant order.

    Each shake must be a distinct (held job, hold start) of its event and tenant, holding a
    job of that tenant inside the window, with an integer statistic and a branch index
    unique within the event and tenant.
    """
    specs = _jobs(jobs)
    names = _tenants(tenants)
    by_event = {window.event_id: window for window in windows}
    if len(by_event) != len(windows):
        raise ValueError("Event IDs must be unique")
    indirect = {(event_id, name): 0 for event_id in sorted(by_event) for name in names}
    for record in _attributions(attributions, specs).values():
        window = by_event.get(record.event_id)
        if window is None:
            raise ValueError(f"Attribution row names unknown event {record.event_id}")
        indirect[(record.event_id, record.tenant)] += specs[record.job_id].gpus * record.indirect_ms
    values: dict[tuple[int, str], dict[tuple[int, int], int]] = {key: {} for key in indirect}
    branches: set[tuple[int, str, int]] = set()
    for shake in shakes:
        key = (shake.event_id, shake.tenant)
        if key not in values:
            raise ValueError(f"Shake names unknown event or tenant {key}")
        if type(shake.indirect_gpu_ms) is not int or type(shake.hold_start_ms) is not int:
            raise ValueError(f"Shake statistic and start must be integers {key}")
        window = by_event[shake.event_id]
        if shake.held_job_id == INPUT_SHAKE:
            if shake.hold_start_ms != window.cut_ms:
                raise ValueError(f"An input shake must start at its window's cut {key}")
        else:
            held = specs.get(shake.held_job_id)
            if held is None or held.tenant != shake.tenant:
                raise ValueError(f"Shake holds job {shake.held_job_id} of another tenant")
            if not window.cut_ms <= shake.hold_start_ms <= window.end_ms - SHAKE_MS:
                raise ValueError(f"Shake at {shake.hold_start_ms} is outside its window {key}")
        branch = (shake.event_id, shake.tenant, shake.branch)
        if branch in branches:
            raise ValueError(f"Repeated shake branch {branch}")
        branches.add(branch)
        pair = (
            (shake.held_job_id, shake.branch)
            if shake.held_job_id == INPUT_SHAKE
            else (shake.held_job_id, shake.hold_start_ms)
        )
        if pair in values[key]:
            raise ValueError(f"Repeated shake pair (job, start) {pair} for {key}")
        values[key][pair] = shake.indirect_gpu_ms
    smallest = next((m for m in range(1, 64) if sign_test_p(m, m) <= level), None)
    result: list[ShakenTest] = []
    for (event_id, name), observed in indirect.items():
        shaken = list(values[(event_id, name)].values())
        count = len(shaken)
        same = sum(1 for value in shaken if _sign(value) == _sign(observed))
        p_value = sign_test_p(same, count) if observed != 0 and count else None
        testable = smallest is not None and count >= smallest
        result.append(
            ShakenTest(
                event_id=event_id,
                tenant=name,
                indirect_gpu_ms=observed,
                shake_count=count,
                same_sign=same,
                p_value=p_value,
                testable=testable,
                gated_in=testable and p_value is not None and p_value <= level,
            )
        )
    return tuple(result)
