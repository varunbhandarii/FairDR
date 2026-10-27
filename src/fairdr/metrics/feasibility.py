"""Burden-spread study: per-seed estimands and the pre-registered decision rule.

Throughput-greedy is the evaluated policy; FairDR at eta = 1 is an indicator only. Each
seed's curtailed runs are compared with that seed's zero-event reference by the global
difference of ``fairdr.metrics.core``. The threshold, interval rule and seed count are
fixed before any curtailed run and are never tuned after observing results.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

from fairdr.metrics.core import (
    GPU_HOUR_MS,
    TAU_MS,
    RunMetrics,
    all_charges,
    burden_by_event,
    gini,
    run_metrics,
)
from fairdr.metrics.stats import (
    Interval,
    mean,
    monte_carlo_se,
    paired_bootstrap,
    student_t_interval,
    theil,
)
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.model.records import JobObservation, SimRecords

THRESHOLD = Fraction(3, 2)
"""The worst tenant must carry at least half again the average tenant's slowdown."""
MAX_MISSING = 3
"""Seeds allowed without a defined ratio before the outcome is inconclusive."""
REQUIRED_SEEDS = 30
"""The protocol evaluates exactly seeds 0 to 29."""
SMALL_M1 = Fraction(1, 100)
"""A GO with mean M1 below this is flagged as concentrated but small."""
SENSITIVITY_TAUS_MS = (60_000, 600_000)
COMPARISON_ID = "feasibility.S"
EVALUATED_POLICY = "throughput-greedy"
INDICATOR_POLICY = "fairdr"

type Outcome = Literal["GO", "WEAK", "NO-GO", "INCONCLUSIVE"]


def spread_ratio(values: Mapping[str, Fraction]) -> Fraction | None:
    """``max / mean`` over tenants; undefined when the mean is zero or below."""
    centre = mean(list(values.values()))
    return max(values.values()) / centre if centre > 0 else None


def leave_one_out(values: Mapping[str, Fraction]) -> dict[str, Fraction | None]:
    """The spread ratio recomputed without each tenant in turn."""
    return {
        left_out: spread_ratio({t: v for t, v in values.items() if t != left_out})
        for left_out in values
    }


def repeat_victim(by_event: Mapping[int, Mapping[str, Fraction]]) -> bool | None:
    """Whether the tenant with the largest first-event ``D_u`` also has the largest second.

    Undefined (None) without two events or when either event's maximum is zero or tied.
    """
    if len(by_event) < 2:
        return None
    leaders = []
    for event_id in sorted(by_event)[:2]:
        burden = by_event[event_id]
        top = max(burden.values())
        winners = [tenant for tenant, value in burden.items() if value == top]
        if top <= 0 or len(winners) != 1:
            return None
        leaders.append(winners[0])
    return leaders[0] == leaders[1]


@dataclass(frozen=True, slots=True)
class SeedResult:
    """Every per-seed estimand of the study for one policy."""

    seed: int
    policy: str
    valid: bool
    tenant_slowdown: dict[str, Fraction]
    direct_per_quota_ms: dict[str, Fraction]
    direct_by_event: dict[int, dict[str, Fraction]]
    attributed_gpu_per_quota_ms: dict[str, Fraction]
    exposure_jobs: dict[str, int]
    exposure_gpu_hours: dict[str, Fraction]
    ratio: Fraction | None
    direct_ratio: Fraction | None
    gini: Fraction
    theil: float
    repeat_victim: bool | None
    leave_one_out: dict[str, Fraction | None]
    tau_ratios: dict[int, Fraction | None]
    ratio_without_cancelled: Fraction | None
    worst_tenant: str
    m1: Fraction
    m2: Fraction
    direct_share: dict[str, Fraction | None]


def seed_result(
    seed: int,
    policy: str,
    *,
    valid: bool,
    jobs: Sequence[JobSpec],
    tenants: Sequence[TenantSpec],
    events: Sequence[CurtailmentEvent],
    horizon_ms: int,
    reference: Sequence[JobObservation],
    records: SimRecords,
    observations: Sequence[JobObservation],
    cancelled: Collection[int],
) -> SeedResult:
    """Compute the primary ratio and every secondary measure for one curtailed run."""

    def metrics(*, tau_ms: int = TAU_MS, exclude: Collection[int] = ()) -> RunMetrics:
        return run_metrics(
            jobs,
            tenants,
            events,
            horizon_ms,
            reference,
            records,
            observations,
            tau_ms=tau_ms,
            exclude=exclude,
        )

    main = metrics()
    by_event = burden_by_event(all_charges(records, observations), tenants)
    spec = {job.job_id: job for job in jobs}
    exposure_jobs = dict.fromkeys(main.tenant_slowdown, 0)
    gpu_ms = dict.fromkeys(main.tenant_slowdown, 0)
    for job_id in main.exposure:
        job = spec[job_id]
        exposure_jobs[job.tenant] += 1
        gpu_ms[job.tenant] += job.gpus * job.service_ms
    clipped = [max(value, Fraction(0)) for value in main.tenant_slowdown.values()]
    return SeedResult(
        seed=seed,
        policy=policy,
        valid=valid,
        tenant_slowdown=main.tenant_slowdown,
        direct_per_quota_ms=main.direct_per_quota_ms,
        direct_by_event=by_event,
        attributed_gpu_per_quota_ms=main.attributed_gpu_per_quota_ms,
        exposure_jobs=exposure_jobs,
        exposure_gpu_hours={t: Fraction(v, GPU_HOUR_MS) for t, v in gpu_ms.items()},
        ratio=spread_ratio(main.tenant_slowdown),
        direct_ratio=spread_ratio(main.direct_per_quota_ms),
        gini=gini(clipped),
        theil=theil(clipped),
        repeat_victim=repeat_victim(by_event),
        leave_one_out=leave_one_out(main.tenant_slowdown),
        tau_ratios={
            tau: spread_ratio(metrics(tau_ms=tau).tenant_slowdown) for tau in SENSITIVITY_TAUS_MS
        },
        ratio_without_cancelled=spread_ratio(metrics(exclude=cancelled).tenant_slowdown),
        worst_tenant=main.worst_tenant,
        m1=main.worst_slowdown,
        m2=main.mean_slowdown,
        direct_share=main.direct_share,
    )


@dataclass(frozen=True, slots=True)
class Decision:
    """The rule's outcome with every number it used."""

    outcome: Outcome
    reasons: tuple[str, ...]
    seeds: int
    seeds_without_ratio: int
    mean_ratio: Fraction | None
    t_interval: Interval | None
    bootstrap_interval: Interval | None
    lower: float | None
    monte_carlo_se: float | None
    mean_m1: Fraction | None
    concentrated_but_small: bool


def decide(
    evaluated: Sequence[SeedResult],
    *,
    all_runs_valid: bool,
    identity_passed: bool,
    analysis_seed: int = 0,
    required_seeds: int = REQUIRED_SEEDS,
) -> Decision:
    """Apply the pre-registered rule to the evaluated policy's seeds.

    GO needs the lower of the two lower ends above 1.5, every run valid, zero-event
    identity passing, exactly ``required_seeds`` seeds and at most three seeds without a
    ratio. Another seed count, more missing seeds or any
    invalid run is INCONCLUSIVE; so is a failed identity check, because the comparison
    then cannot be trusted. Otherwise a mean at or below 1.5 is NO-GO and the rest WEAK.
    """
    ratios = [result.ratio for result in evaluated if result.ratio is not None]
    missing = len(evaluated) - len(ratios)
    centre = mean(ratios) if ratios else None
    t_interval = student_t_interval(ratios) if len(ratios) >= 2 else None
    boot = (
        paired_bootstrap(ratios, comparison_id=COMPARISON_ID, analysis_seed=analysis_seed)
        if len(ratios) >= 2
        else None
    )
    lower = min(t_interval.lower, boot.lower) if t_interval and boot else None
    reasons: list[str] = []
    if len(evaluated) != required_seeds:
        reasons.append(f"{len(evaluated)} seeds evaluated ({required_seeds} required)")
    if missing > MAX_MISSING:
        reasons.append(f"{missing} seeds have no ratio (at most {MAX_MISSING} allowed)")
    if not all_runs_valid:
        reasons.append("at least one run is invalid")
    if not identity_passed:
        reasons.append("zero-event identity did not pass")
    if len(ratios) < 2:
        reasons.append("fewer than two seeds have a ratio")

    outcome: Outcome
    if reasons:
        outcome = "INCONCLUSIVE"
    elif centre is not None and centre <= THRESHOLD:
        outcome = "NO-GO"
    elif lower is not None and lower > THRESHOLD:
        outcome = "GO"
    else:
        outcome = "WEAK"
    mean_m1 = mean([result.m1 for result in evaluated]) if evaluated else None
    return Decision(
        outcome=outcome,
        reasons=tuple(reasons),
        seeds=len(evaluated),
        seeds_without_ratio=missing,
        mean_ratio=centre,
        t_interval=t_interval,
        bootstrap_interval=boot,
        lower=lower,
        monte_carlo_se=monte_carlo_se(ratios) if len(ratios) >= 2 else None,
        mean_m1=mean_m1,
        concentrated_but_small=outcome == "GO" and mean_m1 is not None and mean_m1 < SMALL_M1,
    )
