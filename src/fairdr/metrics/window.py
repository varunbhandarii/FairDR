"""Waiting mass and the re-synchronization diagnostic of the attribution window.

A job's projected completion ``C_j(t) = t + S_j - P_j(t)`` grows at rate 1 exactly while
the job has arrived, is unfinished and makes no progress (queued, deferred, paused,
checkpointing or restoring), and jumps up by the lost service at a rollback. So for
tenant ``u`` and event ``e``, with both branches equal at the cut ``c_e``,

    A(u,e)(T) = integral over [c_e, T) of (W_curt,u - W_cf,u) dt
                + (rollback GPU-ms of u in the curtailed branch over [c_e, T))
                - (the same in the counterfactual branch),

where ``W_b,u(t)`` sums the GPUs of ``u``'s waiting jobs in branch ``b``. Attribution is
final once the two branches' waiting GPUs agree for good: the queues have re-synchronized.
Both quantities come from each branch's transition and charge records, so one long branch
per event evaluates every shorter window. Values are exact integers.

The headline window runs to the next notice or the horizon; fixed windows are a
sensitivity. The share of GPU-weighted |A| from re-synchronized pairs is a diagnostic,
reported exactly and with a tolerance of ``RESYNC_TOLERANCE`` of the larger branch's
waiting GPUs. Under backfill the queues can keep differing slightly, or by turns in either
direction, while ``A`` barely moves, so finality is measured directly as well: the late
accrual ``A(u,e)(T) - A(u,e)(T - L)`` over the window's final ``L = LATE_ACCRUAL_MS``,
whose share of |A| is small once ``A`` has settled.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction

from fairdr.metrics.api import WaitingRecord
from fairdr.model.inputs import JobSpec
from fairdr.model.records import DirectCharge, JobState, TransitionKind, TransitionRecord

WAITING_STATES = frozenset(
    (
        JobState.QUEUED,
        JobState.DEFERRED,
        JobState.PAUSED,
        JobState.CHECKPOINTING,
        JobState.RESTORING,
    )
)
"""Arrived, unfinished states in which a job makes no progress."""
RESYNC_MS = 3_600_000
"""How long the branches' waiting GPUs must agree for a pair to count as re-synchronized."""
RESYNC_TOLERANCE = Fraction(1, 100)
"""The sensitivity version's tolerance: at every instant of the final hour the branches'
waiting GPUs may differ by up to this share of the larger of the two."""
HOUR_MS = 3_600_000
WINDOW_GRID_MS = (HOUR_MS, 3 * HOUR_MS, 6 * HOUR_MS, 12 * HOUR_MS)
"""Fixed windows ``W`` after the event's end; the last option runs to the next notice."""
LATE_ACCRUAL_MS = 6 * HOUR_MS
"""The final span ``L`` of a window over which the late accrual of ``A`` is measured."""


def waiting_records(
    event_id: int,
    branch: str,
    jobs: Sequence[JobSpec],
    transitions: Iterable[TransitionRecord],
    charges: Iterable[DirectCharge],
    start_ms: int,
    end_ms: int,
) -> tuple[WaitingRecord, ...]:
    """Each tenant's waiting GPUs over ``[start_ms, end_ms)`` as a step function.

    One row at ``start_ms`` per tenant, then a row wherever the waiting GPUs change or a
    rollback adds lost service (``rollback_gpu_ms``, GPU-ms at that instant). States
    after every transition at an instant hold from that instant on.
    """
    specs = {job.job_id: job for job in jobs}
    tenants = sorted({job.tenant for job in jobs}, key=lambda name: name.encode("utf-8"))
    state: dict[int, JobState] = dict.fromkeys(specs, JobState.NOT_ARRIVED)
    level = dict.fromkeys(tenants, 0)
    changes: dict[tuple[int, str], int] = {}
    for record in transitions:
        if record.kind is not TransitionKind.JOB_STATE or record.job_id is None:
            continue
        if record.time_ms >= end_ms:
            break
        job = specs[record.job_id]
        assert record.state_after is not None
        before = state[job.job_id] in WAITING_STATES
        after = record.state_after in WAITING_STATES
        state[job.job_id] = record.state_after
        delta = job.gpus * (int(after) - int(before))
        if not delta:
            continue
        if record.time_ms <= start_ms:
            level[job.tenant] += delta
        else:
            key = (record.time_ms, job.tenant)
            changes[key] = changes.get(key, 0) + delta
    lost: dict[tuple[int, str], int] = {}
    for charge in charges:
        if charge.kind == "rollback" and start_ms <= charge.interval_start_ms < end_ms:
            key = (charge.interval_start_ms, charge.tenant)
            lost[key] = lost.get(key, 0) + charge.gpu_ms
    rows = [
        WaitingRecord(
            event_id, branch, tenant, start_ms, level[tenant], lost.get((start_ms, tenant), 0)
        )
        for tenant in tenants
    ]
    for time_ms, tenant in sorted(
        set(changes) | {key for key in lost if key[0] > start_ms},
        key=lambda key: (key[0], key[1].encode("utf-8")),
    ):
        level[tenant] += changes.get((time_ms, tenant), 0)
        rows.append(
            WaitingRecord(
                event_id, branch, tenant, time_ms, level[tenant], lost.get((time_ms, tenant), 0)
            )
        )
    return tuple(rows)


def _steps(rows: Iterable[WaitingRecord], tenant: str) -> list[WaitingRecord]:
    selected = sorted((row for row in rows if row.tenant == tenant), key=lambda row: row.time_ms)
    if not selected:
        raise ValueError(f"No waiting rows for tenant {tenant!r}")
    return selected


def waiting_mass(rows: Iterable[WaitingRecord], tenant: str, end_ms: int) -> int:
    """GPU-ms of ``integral W dt`` plus rollback jumps over ``[first row, end_ms)``."""
    steps = _steps(rows, tenant)
    total = 0
    for index, row in enumerate(steps):
        if row.time_ms >= end_ms:
            break
        stop = min(end_ms, steps[index + 1].time_ms) if index + 1 < len(steps) else end_ms
        total += row.waiting_gpus * (stop - row.time_ms) + row.rollback_gpu_ms
    return total


def attributed_from_waiting(
    curtailed: Iterable[WaitingRecord],
    counterfactual: Iterable[WaitingRecord],
    tenant: str,
    end_ms: int,
) -> int:
    """``A(u,e)(T)`` in GPU-ms by the waiting-mass identity."""
    return waiting_mass(curtailed, tenant, end_ms) - waiting_mass(counterfactual, tenant, end_ms)


def _level_at(steps: Sequence[WaitingRecord], time_ms: int) -> int:
    level = 0
    for row in steps:
        if row.time_ms > time_ms:
            break
        level = row.waiting_gpus
    return level


def resynchronized(
    curtailed: Iterable[WaitingRecord],
    counterfactual: Iterable[WaitingRecord],
    tenant: str,
    end_ms: int,
    *,
    span_ms: int = RESYNC_MS,
    tolerance: Fraction = Fraction(0),
) -> bool:
    """True when the branches' waiting GPUs agree, with no rollback, over the final span.

    The span is ``[max(start, end - span_ms), end_ms)``. With a ``tolerance``, agreeing means
    ``|W_curt - W_cf| <= tolerance * max(W_curt, W_cf)`` at every instant of the span; the
    default 0 asks for equality.
    """
    if not 0 <= tolerance < 1:
        raise ValueError("The tolerance must lie in [0, 1)")
    left, right = _steps(curtailed, tenant), _steps(counterfactual, tenant)
    begin = max(left[0].time_ms, end_ms - span_ms)
    times = {begin} | {row.time_ms for row in (*left, *right) if begin <= row.time_ms < end_ms}
    for time_ms in times:
        ours, theirs = _level_at(left, time_ms), _level_at(right, time_ms)
        if abs(ours - theirs) > tolerance * max(ours, theirs):
            return False
    return not any(row.rollback_gpu_ms and begin <= row.time_ms < end_ms for row in (*left, *right))


def late_accrual(
    curtailed: Iterable[WaitingRecord],
    counterfactual: Iterable[WaitingRecord],
    tenant: str,
    end_ms: int,
    *,
    span_ms: int = LATE_ACCRUAL_MS,
) -> int:
    """The part of ``A(u,e)(T)`` that accrued over the final span, in GPU-ms.

    ``late = A(u,e)(T) - A(u,e)(max(c_e, T - span_ms))`` with ``T = end_ms`` and ``c_e`` the
    first row (the cut): the waiting-GPU difference integrated over
    ``[max(c_e, T - span_ms), T)`` plus the rollback jumps in that span. Where
    ``T - span_ms`` falls at or before the cut, the late part is the whole of
    ``A(u,e)(T)``, since ``A(u,e)(c_e) = 0``: a window that short cannot show that ``A``
    has settled, so the pair counts as wholly late. ``|late|`` can exceed ``|A(u,e)(T)|``
    when ``A`` shrinks or changes sign within the span.
    """
    if span_ms <= 0:
        raise ValueError("The span must be positive")
    left, right = _steps(curtailed, tenant), _steps(counterfactual, tenant)
    begin = max(left[0].time_ms, end_ms - span_ms)
    return attributed_from_waiting(left, right, tenant, end_ms) - attributed_from_waiting(
        left, right, tenant, begin
    )


@dataclass(frozen=True, slots=True)
class WindowOption:
    """One window: |A| totals, the re-synchronized shares and the late-accrual shares.

    ``window_ms`` is ``W`` after each event's end, or ``None`` for "to the next notice".
    The ``tolerant_`` fields count pairs re-synchronized within ``RESYNC_TOLERANCE``.
    ``late_abs_gpu_ms`` sums each pair's ``|late|`` (``late_accrual``) and
    ``late_net_gpu_ms`` the signed ``late``; ``late_share`` is ``late_abs_gpu_ms`` and
    ``late_net_share`` is ``|late_net_gpu_ms|``, each over ``total_abs_gpu_ms``. Every
    share is ``None`` when that total is 0.
    """

    window_ms: int | None
    total_abs_gpu_ms: int
    resynchronized_abs_gpu_ms: int
    share: Fraction | None
    pairs: int
    resynchronized_pairs: int
    tolerant_abs_gpu_ms: int = 0
    tolerant_share: Fraction | None = None
    tolerant_pairs: int = 0
    late_abs_gpu_ms: int = 0
    late_share: Fraction | None = None
    late_net_gpu_ms: int = 0
    late_net_share: Fraction | None = None


def evaluate_windows(
    long_windows: Mapping[int, tuple[int, int, int]],
    waiting: Sequence[WaitingRecord],
    tenants: Sequence[str],
    *,
    grid_ms: Sequence[int] = WINDOW_GRID_MS,
    tolerance: Fraction = RESYNC_TOLERANCE,
    late_ms: int = LATE_ACCRUAL_MS,
) -> tuple[WindowOption, ...]:
    """Every window from one long branch per event, with the re-synchronized and late shares.

    ``long_windows`` maps each event to ``(cut_ms, event_end_ms, long_end_ms)``, the long
    branch running from the cut to the next notice or the horizon. A candidate ``W`` ends
    each window at ``min(event_end + W, long_end)``; the last option is the long end. Late
    accrual is measured over each window's final ``late_ms``.
    """
    by_event: dict[int, dict[str, list[WaitingRecord]]] = {}
    for row in waiting:
        by_event.setdefault(row.event_id, {}).setdefault(row.branch, []).append(row)
    options: list[WindowOption] = []
    for window_ms in (*grid_ms, None):
        total = resynced = pairs = synced_pairs = tolerant = tolerant_pairs = 0
        late_abs = late_net = 0
        for event_id, (_, event_end_ms, long_end_ms) in sorted(long_windows.items()):
            end_ms = (
                long_end_ms if window_ms is None else min(event_end_ms + window_ms, long_end_ms)
            )
            branches = by_event[event_id]
            curtailed, counterfactual = branches["curtailed"], branches["counterfactual"]
            for tenant in tenants:
                magnitude = abs(attributed_from_waiting(curtailed, counterfactual, tenant, end_ms))
                pairs += 1
                total += magnitude
                if resynchronized(curtailed, counterfactual, tenant, end_ms):
                    synced_pairs += 1
                    resynced += magnitude
                if resynchronized(curtailed, counterfactual, tenant, end_ms, tolerance=tolerance):
                    tolerant_pairs += 1
                    tolerant += magnitude
                late = late_accrual(curtailed, counterfactual, tenant, end_ms, span_ms=late_ms)
                late_abs += abs(late)
                late_net += late
        options.append(
            WindowOption(
                window_ms,
                total,
                resynced,
                Fraction(resynced, total) if total else None,
                pairs,
                synced_pairs,
                tolerant,
                Fraction(tolerant, total) if total else None,
                tolerant_pairs,
                late_abs_gpu_ms=late_abs,
                late_share=Fraction(late_abs, total) if total else None,
                late_net_gpu_ms=late_net,
                late_net_share=Fraction(abs(late_net), total) if total else None,
            )
        )
    return tuple(options)
