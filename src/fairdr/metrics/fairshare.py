"""The 1/N-share reference: each job's ideal finish time on a fair share of its partition.

Themis's finish-time fairness compares a job's finish with ``T_id``, its finish on a
1/N share of the cluster. Here the share is of the job's own tenant partition (quota
``q_u``) and the contention is GPU-demand weighted: ``D_j`` is the time-average, over the
job's lifetime ``[a_j, e_j)`` in the zero-event reference, of the GPUs demanded by the
tenant's present jobs (arrived and unfinished, ``j`` included), with ``e_j`` the reference
finish or ``H``. Then

    T_id,j = a_j + R_j * max(1, D_j / q_u),

with ``R_j`` the isolated runtime. When the tenant's jobs have equal sizes, ``D = N * g``
and this is Themis's ``max(1, N * g / q)``; with unequal sizes a partition whose present
jobs fit gives each job its full demand. The reference fixes the contention, so the ideal
is the same for every policy of a seed. Everything is exact (integers and fractions).

The functions are pure and import no engine or policy code, so an online policy can use
``mean_load`` and ``ideal_finish_ms`` with presence intervals observed up to its decision
time and predicted runtimes.
"""

from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.model.inputs import JobSpec, TenantSpec
from fairdr.model.records import JobObservation


def mean_load(intervals: Iterable[tuple[int, int, int]], start_ms: int, end_ms: int) -> Fraction:
    """Time-average over ``[start_ms, end_ms)`` of the summed weight of the half-open
    intervals ``(begin_ms, end_ms, weight)`` that cover each instant."""
    if not start_ms < end_ms:
        raise ValueError("The averaging span must be nonempty")
    total = 0
    for begin, end, weight in intervals:
        total += weight * max(0, min(end, end_ms) - max(begin, start_ms))
    return Fraction(total, end_ms - start_ms)


def ideal_finish_ms(arrival_ms: int, runtime_ms: int, contention: Fraction) -> Fraction:
    """``T_id = arrival + runtime * max(1, contention)``."""
    if runtime_ms < 0 or contention < 0:
        raise ValueError("Runtime and contention must be nonnegative")
    return arrival_ms + runtime_ms * max(Fraction(1), Fraction(contention))


@dataclass(frozen=True, slots=True)
class FairShareIdeal:
    """One job's fair-share ideal: mean present demand, contention and ideal duration.

    ``ideal_ms`` is ``T_id - a_j``, the duration on the fair share.
    """

    job_id: int
    load_gpus: Fraction
    contention: Fraction
    ideal_ms: Fraction


def fair_share_ideals(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    reference: Sequence[JobObservation],
    horizon_ms: int,
    runtime_ms: dict[int, int] | None = None,
) -> dict[int, FairShareIdeal]:
    """Every job's ideal from the zero-event reference observed at ``horizon_ms``.

    ``runtime_ms`` gives each job's isolated runtime ``R_j``; it defaults to the service
    time. Per tenant, the present demand is one step function, so each job's mean is a
    difference of its exact integral at the job's own arrival and end.
    """
    quotas = {tenant.tenant: tenant.quota_gpus for tenant in tenants}
    seen = {observation.job_id: observation for observation in reference}
    if len(seen) != len(reference) or seen.keys() != {job.job_id for job in jobs}:
        raise ValueError("The reference must observe exactly the input jobs")
    spans: dict[int, tuple[int, int]] = {}
    steps: dict[str, dict[int, int]] = {tenant: {} for tenant in quotas}
    for job in jobs:
        if job.tenant not in quotas:
            raise ValueError(f"Job {job.job_id} names an unknown tenant")
        finish = seen[job.job_id].finish_ms
        end = horizon_ms if finish is None else finish
        if not job.submit_ms < end <= horizon_ms:
            raise ValueError(f"Job {job.job_id} has no lifetime in (submit, horizon]")
        spans[job.job_id] = (job.submit_ms, end)
        step = steps[job.tenant]
        step[job.submit_ms] = step.get(job.submit_ms, 0) + job.gpus
        step[end] = step.get(end, 0) - job.gpus
    integrals: dict[str, tuple[list[int], list[int]]] = {}
    for tenant, step in steps.items():
        times = sorted(step)
        cumulative = [0] * len(times)
        level = 0
        for index in range(1, len(times)):
            level += step[times[index - 1]]
            cumulative[index] = cumulative[index - 1] + level * (times[index] - times[index - 1])
        integrals[tenant] = (times, cumulative)
    result: dict[int, FairShareIdeal] = {}
    for job in jobs:
        times, cumulative = integrals[job.tenant]
        start, end = spans[job.job_id]
        area = cumulative[bisect_left(times, end)] - cumulative[bisect_left(times, start)]
        load = Fraction(area, end - start)
        contention = load / quotas[job.tenant]
        runtime = job.service_ms if runtime_ms is None else runtime_ms[job.job_id]
        result[job.job_id] = FairShareIdeal(
            job.job_id,
            load,
            contention,
            ideal_finish_ms(job.submit_ms, runtime, contention) - job.submit_ms,
        )
    return result
