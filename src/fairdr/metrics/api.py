"""Typed metrics boundary. Values are exact fractions; decimal strings are export only."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Protocol

from fairdr.model.records import JobObservation, SimRecords


@dataclass(frozen=True, slots=True)
class AttributionRecord:
    """Per-job outcome of one event's counterfactual fork over its window.

    ``direct_ms`` is the ledger time the event adds inside its window (curtailed minus
    counterfactual), ``indirect_ms = attributed_ms - direct_ms``, and ``residual_ms`` is
    the event's own ledger time after its window that no later window attributes. The
    headline delay is ``direct_ms + residual_ms`` plus ``indirect_ms`` when gated in.
    """

    event_id: int
    job_id: int
    tenant: str
    window_end_ms: int
    attributed_ms: int
    direct_ms: int
    indirect_ms: int
    residual_ms: int


@dataclass(frozen=True, slots=True)
class PlaceboRecord:
    """Tenant-level statistic from one placebo branch of one event."""

    event_id: int
    tenant: str
    branch: int
    held_job_id: int
    statistic_gpu_ms: int
    hold_offset_ms: int


@dataclass(frozen=True, slots=True)
class WaitingRecord:
    """One step of a tenant's waiting GPUs in one branch of an event's window.

    ``waiting_gpus`` holds from ``time_ms`` to the tenant's next row; ``rollback_gpu_ms`` is
    the lost service (GPU-ms) of rollbacks at exactly ``time_ms``. ``branch`` is
    ``curtailed`` or ``counterfactual``.
    """

    event_id: int
    branch: str
    tenant: str
    time_ms: int
    waiting_gpus: int
    rollback_gpu_ms: int


@dataclass(frozen=True, slots=True)
class ShakeRecord:
    """Tenant-level indirect harm in one shaken pair of branches of one event.

    The same execution holds, one job per tenant, ran in a curtailed fork (event kept) and
    in a counterfactual fork; ``indirect_gpu_ms`` is the tenant's ``I`` between those two
    forks. ``hold_start_ms`` is when this tenant's held job was held.
    """

    event_id: int
    tenant: str
    branch: int
    held_job_id: int
    hold_start_ms: int
    indirect_gpu_ms: int


@dataclass(frozen=True, slots=True)
class DosePlaceboRecord:
    """Tenant-level statistic from one dose-matched placebo branch of one event.

    The held job of the tenant was held for ``hold_ms``, the tenant's matched dose, from
    ``hold_offset_ms`` after the notice in the counterfactual branch.
    """

    event_id: int
    tenant: str
    branch: int
    held_job_id: int
    statistic_gpu_ms: int
    hold_offset_ms: int
    hold_ms: int


@dataclass(frozen=True, slots=True)
class TenantMetrics:
    """One tenant's exported row.

    ``mean_bounded_slowdown`` is the mean over the tenant's finished exposure jobs and is
    ``None`` when it has none, for example with an empty exposure set or an empty
    calendar. ``attributed_slowdown`` is ``x_u``, which is 0 for an empty exposure set.
    ``fair_share_slowdown`` is the mean over the exposure jobs of the finish-time ratio
    against the 1/N-share ideal (``None`` without an exposure job).
    """

    tenant: str
    direct_gpu_ms: int
    mean_bounded_slowdown: Fraction | None
    attributed_slowdown: Fraction | None
    fair_share_slowdown: Fraction | None = None


class MetricsCalculator(Protocol):
    def summarize(
        self,
        reference: tuple[JobObservation, ...],
        curtailed: SimRecords,
        observations: tuple[JobObservation, ...],
        attributions: tuple[AttributionRecord, ...],
        placebos: tuple[PlaceboRecord, ...],
    ) -> tuple[TenantMetrics, ...]: ...
