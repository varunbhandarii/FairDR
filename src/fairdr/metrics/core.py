"""Exact per-run metrics from engine output, against the same seed's zero-event reference.

Attributed delay here is the global difference ``A_j = C_j^curt(H) - C_j^ref(H)``,
ungated. The forked per-event attribution and its placebo gate are computed separately
and never substituted for it. Every ratio is a ``Fraction``; decimal strings are export
only. Definitions follow the metrics specification sections 2, 3 and 6.
"""

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.metrics.api import TenantMetrics
from fairdr.metrics.fairshare import fair_share_ideals
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import DirectCharge, JobObservation, JobState, SimRecords

TAU_MS = 10_000
"""Bounded-slowdown and attributed-slowdown floor on the isolated runtime."""
WINDOW_MS: int | None = None
"""Attribution window ``W`` after an event's end. ``None``, the default, has no fixed
length: each event's window runs to the next notice or the horizon."""
SENSITIVITY_WINDOW_MS = 43_200_000
"""The fixed 12-hour window of the sensitivity analysis."""
GPU_HOUR_MS = 3_600_000
"""GPU-milliseconds per GPU-hour."""
JAIN_MIN_TOTAL = Fraction(1, 100)
"""Jain's index is undefined when the summed clipped tenant slowdown is below this."""
SLOT_TIME_KINDS = frozenset(("signal_checkpoint", "pause", "restore", "defer"))
"""Charge kinds that hold quota slots over an interval; rollback is instantaneous."""
WASTED_KINDS = frozenset(("rollback", "signal_checkpoint", "restore"))
"""Charge kinds that occupy GPUs without useful work; pause and deferral release them."""


def isolated_runtime_ms(job: JobSpec) -> int:
    """``R_j``: service plus the periodic checkpoints an uninterrupted run would take."""
    if job.ckpt_interval_ms is None:
        return job.service_ms
    return job.service_ms + job.ckpt_stall_ms * ((job.service_ms - 1) // job.ckpt_interval_ms)


def bounded_slowdown(job: JobSpec, finish_ms: int, *, tau_ms: int = TAU_MS) -> Fraction:
    """``max(1, (f_j - a_j) / max(R_j, tau))``."""
    return max(
        Fraction(1), Fraction(finish_ms - job.submit_ms, max(isolated_runtime_ms(job), tau_ms))
    )


def nearest_rank(values: Iterable[Fraction], percent: Fraction | int) -> Fraction:
    """The ``percent``-th nearest-rank percentile, ``x(ceil(p * n / 100))``."""
    ordered = sorted(values)
    if not ordered:
        raise ValueError("A percentile needs at least one value")
    if not 0 < percent <= 100:
        raise ValueError("Percent must lie in (0, 100]")
    return ordered[math.ceil(Fraction(percent) * len(ordered) / 100) - 1]


def window_ends(
    events: Sequence[CurtailmentEvent], horizon_ms: int, *, window_ms: int | None = WINDOW_MS
) -> dict[int, int]:
    """``T_e = min(end_e + W, notice_{e+1}, H)`` for every event, keyed by event ID.

    Without a fixed ``W`` (``window_ms`` ``None``), ``T_e = min(notice_{e+1}, H)``.
    """
    if window_ms is not None and (type(window_ms) is not int or window_ms < 0):
        raise ValueError("The attribution window must be a nonnegative integer or None")
    ordered = sorted(events, key=lambda event: (event.notice_ms, event.event_id))
    ends: dict[int, int] = {}
    for index, event in enumerate(ordered):
        end = horizon_ms if window_ms is None else min(event.end_ms + window_ms, horizon_ms)
        if index + 1 < len(ordered):
            end = min(end, ordered[index + 1].notice_ms)
        ends[event.event_id] = end
    return ends


def _by_job(observations: Sequence[JobObservation]) -> dict[int, JobObservation]:
    result = {observation.job_id: observation for observation in observations}
    if len(result) != len(observations):
        raise ValueError("Observations must hold one row per job")
    return result


def _check_horizon(observation: JobObservation, horizon_ms: int) -> None:
    if observation.finish_ms is not None and observation.finish_ms > horizon_ms:
        raise ValueError(f"Job {observation.job_id} finishes after the observation horizon")


def global_delay(
    reference: Sequence[JobObservation], curtailed: Sequence[JobObservation], horizon_ms: int
) -> dict[int, int]:
    """``A_j = C_j^curt(H) - C_j^ref(H)`` for every job, both read at ``run_until(H)``.

    ``C_j(H)`` is the finish time if the job finished, else ``H + S_j - P_j(H)``. When
    neither branch finished, ``S_j`` cancels and ``A_j = P_ref - P_curt``; otherwise a
    finished branch's retained progress equals ``S_j``.
    """
    ref, curt = _by_job(reference), _by_job(curtailed)
    if ref.keys() != curt.keys():
        raise ValueError("Reference and curtailed runs must observe the same jobs")
    delays: dict[int, int] = {}
    for job_id in sorted(ref):
        before, after = ref[job_id], curt[job_id]
        if (before.tenant, before.gpus) != (after.tenant, after.gpus):
            raise ValueError(f"Job {job_id} differs between the reference and curtailed runs")
        _check_horizon(before, horizon_ms)
        _check_horizon(after, horizon_ms)
        if before.finish_ms is None and after.finish_ms is None:
            delays[job_id] = before.progress_ms - after.progress_ms
            continue
        services = {o.progress_ms for o in (before, after) if o.finish_ms is not None}
        if len(services) != 1:
            raise ValueError(f"Job {job_id} finished with different service in two runs")
        service = services.pop()

        def completion(observation: JobObservation, service_ms: int = service) -> int:
            if observation.finish_ms is not None:
                return observation.finish_ms
            return horizon_ms + service_ms - observation.progress_ms

        delays[job_id] = completion(after) - completion(before)
    return delays


def exposure_set(
    jobs: Sequence[JobSpec],
    reference: Sequence[JobObservation],
    events: Sequence[CurtailmentEvent],
    horizon_ms: int,
    *,
    window_ms: int | None = WINDOW_MS,
) -> frozenset[int]:
    """Jobs with ``a_j < T_e`` and a reference finish after ``c_e`` for at least one event.

    A job unfinished in the reference at ``H`` finishes after every cut. The set depends
    only on the reference run and the calendar, so it is the same for every policy.
    """
    ref = _by_job(reference)
    ends = window_ends(events, horizon_ms, window_ms=window_ms)
    exposed: set[int] = set()
    for job in jobs:
        finish = ref[job.job_id].finish_ms
        if any(
            job.submit_ms < ends[event.event_id] and (finish is None or finish > event.notice_ms)
            for event in events
        ):
            exposed.add(job.job_id)
    return frozenset(exposed)


def all_charges(
    records: SimRecords, observations: Sequence[JobObservation]
) -> tuple[DirectCharge, ...]:
    """Emitted charge records plus each job's pending slice at the observation boundary."""
    pending = (charge for observation in observations for charge in observation.pending_charges)
    return (*records.charges, *pending)


def _quotas(tenants: Sequence[TenantSpec]) -> dict[str, int]:
    quotas = {tenant.tenant: tenant.quota_gpus for tenant in tenants}
    if len(quotas) != len(tenants):
        raise ValueError("Tenant names must be unique")
    return quotas


def direct_burden(charges: Iterable[DirectCharge], tenants: Sequence[TenantSpec]) -> dict[str, int]:
    """``C_u``: the sum of ``gpu_ms`` over every charge of the tenant, uncapped."""
    totals = dict.fromkeys(_quotas(tenants), 0)
    for charge in charges:
        if charge.tenant not in totals:
            raise ValueError(f"Charge names unknown tenant {charge.tenant!r}")
        totals[charge.tenant] += charge.gpu_ms
    return totals


def quota_capped_burden(
    charges: Iterable[DirectCharge], tenants: Sequence[TenantSpec]
) -> dict[str, int]:
    """FairDR's ledger numerator: at most the quota's worth of slot time at each instant.

    Over every elementary interval, a tenant's concurrent slot-time charges add
    ``min(quota, their total GPUs) * duration``; rollbacks add their ``gpu_ms`` in full.
    The sweep does not depend on how the engine sliced its charges.
    """
    quotas = _quotas(tenants)
    totals = dict.fromkeys(quotas, 0)
    steps: dict[str, dict[int, int]] = {tenant: {} for tenant in quotas}
    for charge in charges:
        if charge.tenant not in quotas:
            raise ValueError(f"Charge names unknown tenant {charge.tenant!r}")
        if charge.kind == "rollback":
            totals[charge.tenant] += charge.gpu_ms
        elif charge.interval_end_ms > charge.interval_start_ms:
            step = steps[charge.tenant]
            step[charge.interval_start_ms] = step.get(charge.interval_start_ms, 0) + charge.gpus
            step[charge.interval_end_ms] = step.get(charge.interval_end_ms, 0) - charge.gpus
    for tenant, step in steps.items():
        held, previous = 0, None
        for time_ms in sorted(step):
            if previous is not None:
                totals[tenant] += min(quotas[tenant], held) * (time_ms - previous)
            held += step[time_ms]
            previous = time_ms
    return totals


def charge_audit(records: SimRecords) -> tuple[str, ...]:
    """Problems with the emitted log; an empty result passes. A failure invalidates a run.

    Record IDs share one sequence and increase strictly within each tuple; every charge has
    ``gpu_ms = gpus * duration_ms``; interval charges last ``end - start``; a rollback has
    equal interval ends.
    """
    problems: list[str] = []
    groups = {
        "transition": [record.record_id for record in records.transitions],
        "charge": [record.record_id for record in records.charges],
        "violation": [record.record_id for record in records.violations],
    }
    for name, ids in groups.items():
        if any(left >= right for left, right in zip(ids, ids[1:], strict=False)):
            problems.append(f"{name} record IDs do not strictly increase")
    combined = [record_id for ids in groups.values() for record_id in ids]
    if len(set(combined)) != len(combined):
        problems.append("record IDs repeat across record types")
    for charge in records.charges:
        problems.extend(f"charge {charge.record_id}: {problem}" for problem in _charge(charge))
    return tuple(problems)


def _charge(charge: DirectCharge) -> list[str]:
    problems: list[str] = []
    if charge.gpus < 1 or charge.duration_ms < 0:
        problems.append("nonpositive GPUs or negative duration")
    if charge.gpu_ms != charge.gpus * charge.duration_ms:
        problems.append("gpu_ms differs from gpus * duration_ms")
    if charge.kind == "rollback":
        if charge.interval_start_ms != charge.interval_end_ms:
            problems.append("rollback interval is not instantaneous")
    elif charge.kind in SLOT_TIME_KINDS:
        if charge.duration_ms != charge.interval_end_ms - charge.interval_start_ms:
            problems.append("interval duration differs from its length")
    else:
        problems.append(f"unknown kind {charge.kind!r}")
    return problems


def observation_audit(
    jobs: Sequence[JobSpec], observations: Sequence[JobObservation], horizon_ms: int
) -> tuple[str, ...]:
    """Work-conservation problems in the observed jobs; an empty result passes."""
    problems: list[str] = []
    seen = _by_job(observations)
    specs = {job.job_id: job for job in jobs}
    if specs.keys() != seen.keys():
        return ("observed jobs differ from the input jobs",)
    for job_id in sorted(specs):
        job, observation = specs[job_id], seen[job_id]
        if (observation.tenant, observation.gpus) != (job.tenant, job.gpus):
            problems.append(f"job {job_id}: tenant or GPUs differ from its input")
        if observation.executed_ms != observation.progress_ms + observation.rollback_ms:
            problems.append(f"job {job_id}: executed time is not progress plus rollback")
        if not 0 <= observation.progress_ms <= job.service_ms:
            problems.append(f"job {job_id}: progress outside [0, service]")
        done = observation.state is JobState.DONE
        if done != (observation.finish_ms is not None):
            problems.append(f"job {job_id}: finish time disagrees with its state")
        if done and observation.progress_ms != job.service_ms:
            problems.append(f"job {job_id}: finished before completing its service")
        if observation.finish_ms is not None and not (
            job.submit_ms < observation.finish_ms <= horizon_ms
        ):
            problems.append(f"job {job_id}: finish outside (submit, horizon]")
    return tuple(problems)


def power_changes(records: SimRecords) -> tuple[tuple[int, int], ...]:
    """``(time_ms, power_after_w)`` for every transition record whose draw changes."""
    return tuple(
        (record.time_ms, record.power_after_w)
        for record in records.transitions
        if record.power_after_w != record.power_before_w
    )


def energy_mj(records: SimRecords, horizon_ms: int) -> int:
    """Integral of whole-cluster draw over ``[0, H)`` from the transition log, in mJ."""
    if not records.transitions:
        raise ValueError("Energy needs at least one transition record")
    power = records.transitions[0].power_before_w
    previous = 0
    total = 0
    for record in records.transitions:
        if record.power_before_w != power:
            raise ValueError(f"Record {record.record_id} breaks the logged power chain")
        if not previous <= record.time_ms <= horizon_ms:
            raise ValueError(f"Record {record.record_id} is out of time order")
        total += power * (record.time_ms - previous)
        power, previous = record.power_after_w, record.time_ms
    return total + power * (horizon_ms - previous)


def useful_gpu_ms(observations: Iterable[JobObservation]) -> int:
    """``U = sum of g_j * P_j(H)``; rolled-back work is already excluded from progress."""
    return sum(observation.gpus * observation.progress_ms for observation in observations)


def wasted_gpu_hours(charges: Iterable[DirectCharge]) -> Fraction:
    """M6: rollback, signal-checkpoint and restore GPU-ms, in GPU-hours."""
    return Fraction(sum(c.gpu_ms for c in charges if c.kind in WASTED_KINDS), GPU_HOUR_MS)


def gini(values: Sequence[Fraction]) -> Fraction:
    """Corrected Gini, ``sum |y_i - y_k| / (2 n^2 mean) * n / (n - 1)``; 0 if the mean is 0."""
    n = len(values)
    total = sum(values, Fraction(0))
    if n < 2 or total == 0:
        return Fraction(0)
    spread = sum((abs(left - right) for left in values for right in values), Fraction(0))
    return spread / (2 * n * total) * Fraction(n, n - 1)


def jain(values: Sequence[Fraction], *, min_total: Fraction = JAIN_MIN_TOTAL) -> Fraction | None:
    """``(sum y)^2 / (n * sum y^2)``; undefined (None) when ``sum y < min_total`` or is 0."""
    total = sum(values, Fraction(0))
    if not values or total < min_total or total == 0:
        return None
    return total * total / (len(values) * sum((value * value for value in values), Fraction(0)))


@dataclass(frozen=True, slots=True)
class Validity:
    """A run is valid only if it has no cap violation and passes both audits."""

    violation_count: int
    excess_mj: int
    charge_problems: tuple[str, ...]
    observation_problems: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return (
            self.violation_count == 0
            and self.excess_mj == 0
            and not self.charge_problems
            and not self.observation_problems
        )


def validity(
    jobs: Sequence[JobSpec],
    records: SimRecords,
    observations: Sequence[JobObservation],
    horizon_ms: int,
) -> Validity:
    return Validity(
        len(records.violations),
        sum(violation.excess_mj for violation in records.violations),
        charge_audit(records),
        observation_audit(jobs, observations, horizon_ms),
    )


@dataclass(frozen=True, slots=True)
class RunMetrics:
    """Exact metrics of one curtailed run against its zero-event reference.

    Per-job maps are keyed by job ID and per-tenant maps by tenant, in UTF-8 order.
    ``None`` marks a value the specification leaves undefined for this run.
    """

    exposure: tuple[int, ...]
    censored: tuple[int, ...]
    delay_ms: dict[int, int]
    attributed_slowdown: dict[int, Fraction]
    bounded_slowdown: dict[int, Fraction]
    tenant_slowdown: dict[str, Fraction]
    attributed_gpu_per_quota_ms: dict[str, Fraction]
    direct_gpu_ms: dict[str, int]
    direct_per_quota_ms: dict[str, Fraction]
    ledger_gpu_ms: dict[str, int]
    ledger_debt_ms: dict[str, Fraction]
    direct_share: dict[str, Fraction | None]
    worst_tenant: str
    worst_slowdown: Fraction
    mean_slowdown: Fraction
    gini: Fraction
    clipped_tenants: int
    jain: Fraction | None
    jain_total: Fraction
    p95_slowdown: Fraction | None
    affected_share: Fraction | None
    p95_affected_slowdown: Fraction | None
    useful_gpu_ms: int
    useful_ratio: Fraction | None
    wasted_gpu_hours: Fraction
    energy_mj: int
    tenant_bsd_mean: dict[str, Fraction | None]
    tenant_bsd_p95: dict[str, Fraction | None]
    gq_jain: Fraction | None
    fair_share_ideal_ms: dict[int, Fraction]
    fair_share_slowdown: dict[int, Fraction]
    tenant_fair_share_slowdown: dict[str, Fraction | None]
    worst_fair_share_slowdown: Fraction | None


def run_metrics(
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    events: Sequence[CurtailmentEvent],
    horizon_ms: int,
    reference: Sequence[JobObservation],
    records: SimRecords,
    observations: Sequence[JobObservation],
    *,
    tau_ms: int = TAU_MS,
    exclude: Collection[int] = (),
    window_ms: int | None = WINDOW_MS,
    attributed_delay_ms: Mapping[int, int] | None = None,
) -> RunMetrics:
    """M1 to M6 and the secondary measures.

    ``events`` is the curtailed run's calendar, which fixes the exposure set. ``exclude``
    removes jobs from the exposure set for sensitivity analyses; they stay in the replay.
    By default a job's attributed delay is the global reference difference. Passing
    ``attributed_delay_ms`` replaces it with the per-event forked sum, such as the gated
    ``sum over e of A*(j,e)``; a job without an entry has delay 0.

    The secondary ``Gq_u`` Jain index uses the same clipping at zero as the slowdown
    indices and is undefined only when the clipped total is 0, since ``Gq_u`` is in ms.

    The scheduler-independent reference: for each exposure job, its fair-share ideal
    duration ``T_id - a_j`` (``fairdr.metrics.fairshare``) and its fair-share slowdown
    ``(C_j(H) - a_j) / max(T_id - a_j, tau)``; per tenant their mean over the exposure
    jobs (``None`` without one), and the worst job's value.
    """
    ordered = tuple(sorted(tenants, key=lambda tenant: tenant.tenant.encode("utf-8")))
    quotas = _quotas(ordered)
    specs = {job.job_id: job for job in jobs}
    if len(specs) != len(jobs) or any(job.tenant not in quotas for job in jobs):
        raise ValueError("Jobs need unique IDs and configured tenants")
    curtailed = _by_job(observations)
    delay = global_delay(reference, observations, horizon_ms)
    if delay.keys() != specs.keys():
        raise ValueError("Observations must cover exactly the input jobs")
    if attributed_delay_ms is not None:
        unknown = set(attributed_delay_ms) - specs.keys()
        if unknown:
            raise ValueError(f"Attributed delays name unknown jobs: {sorted(unknown)}")
        delay = {job_id: attributed_delay_ms.get(job_id, 0) for job_id in sorted(specs)}
    exposed = tuple(
        sorted(
            exposure_set(jobs, reference, events, horizon_ms, window_ms=window_ms)
            - frozenset(exclude)
        )
    )

    slowdown = {
        job_id: Fraction(delay[job_id], max(isolated_runtime_ms(specs[job_id]), tau_ms))
        for job_id in exposed
    }
    censored = tuple(job_id for job_id in exposed if curtailed[job_id].finish_ms is None)
    bsd = {
        job_id: bounded_slowdown(specs[job_id], finish, tau_ms=tau_ms)
        for job_id in exposed
        if (finish := curtailed[job_id].finish_ms) is not None
    }

    # Scheduler-independent reference: projected completion against the 1/N-share ideal.
    ideals = fair_share_ideals(
        jobs,
        ordered,
        reference,
        horizon_ms,
        runtime_ms={job.job_id: isolated_runtime_ms(job) for job in jobs},
    )
    ideal_ms = {job_id: ideals[job_id].ideal_ms for job_id in exposed}
    fair_share = {
        job_id: Fraction(
            _projected(specs[job_id], curtailed[job_id], horizon_ms) - specs[job_id].submit_ms
        )
        / max(ideal_ms[job_id], Fraction(tau_ms))
        for job_id in exposed
    }
    tenant_fair_share: dict[str, Fraction | None] = {}

    tenant_slowdown: dict[str, Fraction] = {}
    attributed_gpu: dict[str, Fraction] = {}
    bsd_mean: dict[str, Fraction | None] = {}
    bsd_p95: dict[str, Fraction | None] = {}
    for tenant in quotas:
        shares = [value for job_id, value in fair_share.items() if specs[job_id].tenant == tenant]
        tenant_fair_share[tenant] = sum(shares, Fraction(0)) / len(shares) if shares else None
        finished = [value for job_id, value in bsd.items() if specs[job_id].tenant == tenant]
        bsd_mean[tenant] = sum(finished, Fraction(0)) / len(finished) if finished else None
        bsd_p95[tenant] = nearest_rank(finished, 95) if finished else None
        members = [job_id for job_id in exposed if specs[job_id].tenant == tenant]
        tenant_slowdown[tenant] = (
            sum((slowdown[job_id] for job_id in members), Fraction(0)) / len(members)
            if members
            else Fraction(0)
        )
        attributed_gpu[tenant] = Fraction(
            sum(job.gpus * delay[job.job_id] for job in jobs if job.tenant == tenant),
            quotas[tenant],
        )

    charges = all_charges(records, observations)
    direct = direct_burden(charges, ordered)
    direct_per_quota = {tenant: Fraction(direct[tenant], quotas[tenant]) for tenant in quotas}
    ledger = quota_capped_burden(charges, ordered)

    values = list(tenant_slowdown.values())
    worst = max(values)
    clipped = [max(value, Fraction(0)) for value in values]
    affected = [value for value in slowdown.values() if value != 0]
    reference_useful = useful_gpu_ms(reference)
    useful = useful_gpu_ms(observations)

    return RunMetrics(
        exposure=exposed,
        censored=censored,
        delay_ms=delay,
        attributed_slowdown=slowdown,
        bounded_slowdown=bsd,
        tenant_slowdown=tenant_slowdown,
        attributed_gpu_per_quota_ms=attributed_gpu,
        direct_gpu_ms=direct,
        direct_per_quota_ms=direct_per_quota,
        ledger_gpu_ms=ledger,
        ledger_debt_ms={tenant: Fraction(ledger[tenant], quotas[tenant]) for tenant in quotas},
        direct_share={
            tenant: (direct_per_quota[tenant] / attributed_gpu[tenant])
            if attributed_gpu[tenant] != 0
            else None
            for tenant in quotas
        },
        worst_tenant=next(tenant for tenant in quotas if tenant_slowdown[tenant] == worst),
        worst_slowdown=worst,
        mean_slowdown=sum(values, Fraction(0)) / len(values),
        gini=gini(clipped),
        clipped_tenants=sum(1 for value in values if value < 0),
        jain=jain(clipped),
        jain_total=sum(clipped, Fraction(0)),
        p95_slowdown=nearest_rank(slowdown.values(), 95) if slowdown else None,
        affected_share=Fraction(len(affected), len(slowdown)) if slowdown else None,
        p95_affected_slowdown=nearest_rank(affected, 95) if affected else None,
        useful_gpu_ms=useful,
        useful_ratio=Fraction(useful, reference_useful) if reference_useful else None,
        wasted_gpu_hours=wasted_gpu_hours(charges),
        energy_mj=energy_mj(records, horizon_ms),
        tenant_bsd_mean=bsd_mean,
        tenant_bsd_p95=bsd_p95,
        gq_jain=jain(
            [max(value, Fraction(0)) for value in attributed_gpu.values()], min_total=Fraction(0)
        ),
        fair_share_ideal_ms=ideal_ms,
        fair_share_slowdown=fair_share,
        tenant_fair_share_slowdown=tenant_fair_share,
        worst_fair_share_slowdown=max(fair_share.values()) if fair_share else None,
    )


def _projected(job: JobSpec, observation: JobObservation, horizon_ms: int) -> int:
    """``C_j(H)``: the finish time, or ``H`` plus the service still to run."""
    if observation.finish_ms is not None:
        return observation.finish_ms
    return horizon_ms + job.service_ms - observation.progress_ms


def tenant_metrics(metrics: RunMetrics) -> tuple[TenantMetrics, ...]:
    """The exported per-tenant rows: direct GPU-ms, mean bounded slowdown, ``x_u`` and the
    mean fair-share slowdown over the tenant's exposure jobs (``None`` without one).

    Every configured tenant gets a row. The bounded-slowdown mean is over the tenant's
    finished exposure jobs and is ``None`` without one; ``x_u`` is 0 for an empty
    exposure set, as ``run_metrics`` computes it.
    """
    return tuple(
        TenantMetrics(
            tenant=tenant,
            direct_gpu_ms=metrics.direct_gpu_ms[tenant],
            mean_bounded_slowdown=metrics.tenant_bsd_mean[tenant],
            attributed_slowdown=slowdown,
            fair_share_slowdown=metrics.tenant_fair_share_slowdown[tenant],
        )
        for tenant, slowdown in metrics.tenant_slowdown.items()
    )


def burden_by_event(
    charges: Iterable[DirectCharge], tenants: Sequence[TenantSpec]
) -> dict[int, dict[str, Fraction]]:
    """Direct burden per quota GPU, ``C_u / q_u``, separately for each cause event."""
    quotas = _quotas(tenants)
    by_event: dict[int, dict[str, int]] = {}
    for charge in charges:
        if charge.tenant not in quotas:
            raise ValueError(f"Charge names unknown tenant {charge.tenant!r}")
        totals = by_event.setdefault(charge.cause_event_id, dict.fromkeys(quotas, 0))
        totals[charge.tenant] += charge.gpu_ms
    return {
        event_id: {tenant: Fraction(totals[tenant], quotas[tenant]) for tenant in quotas}
        for event_id, totals in sorted(by_event.items())
    }
