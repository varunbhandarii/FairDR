"""Per-event forked attribution from branch observations (metrics specification section 4).

Pure functions of engine output: nothing here runs or reads the engine. For event ``e``
with cut ``c_e`` (its notice) and window end ``T_e``:

- the attributed delay ``A(j,e)`` is the difference of the job's projected completions in
  the curtailed and counterfactual branches at ``T_e``;
- the direct delay ``Ddir(j,e)`` is the job's ledger time inside ``[c_e, T_e)`` in the
  curtailed branch minus the same in the counterfactual branch, whatever the charges'
  cause: the ledger time event ``e`` adds inside its window;
- the indirect delay is ``I(j,e) = A(j,e) - Ddir(j,e)``;
- the residual ``R(j,e)`` is event ``e``'s own ledger time after ``T_e`` that no window
  attributes: all of it outside every later window, and inside a later window ``e'`` only
  the time the counterfactual of ``e'`` also carries, so ``e'`` does not see it.

Direct time and the residual are never gated: ``A*(j,e) = Ddir + R + G * I``. Ledger time
is a charge's overlap with a span for interval kinds and a rollback's lost service when
its loss time lies in the span. All values are integer milliseconds or GPU-milliseconds.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from fairdr.metrics.api import AttributionRecord
from fairdr.metrics.core import WINDOW_MS, window_ends
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import DirectCharge, JobObservation


@dataclass(frozen=True, slots=True)
class Window:
    """One event's attribution window ``[cut_ms, end_ms)``.

    ``clipped`` is true when a fixed ``W`` is set and ``end_ms`` is earlier than the event's
    end plus ``W``, that is, when the next notice or the horizon cut the window short.
    Without a fixed ``W`` every window runs to the next notice or the horizon and is never
    clipped.
    """

    event_id: int
    cut_ms: int
    end_ms: int
    clipped: bool


def windows(
    events: Sequence[CurtailmentEvent], horizon_ms: int, window_ms: int | None = WINDOW_MS
) -> tuple[Window, ...]:
    """``T_e = min(end_e + W, notice_{e+1}, H)`` with ``c_e = notice_e``, in notice order.

    ``window_ms`` ``None`` (the default) has no fixed ``W``: ``T_e = min(notice_{e+1}, H)``.

    The ends come from ``window_ends``, which also fixes the exposure set, so the two
    can never disagree. Overlapping notice-to-end intervals and empty windows are rejected.
    """
    if window_ms is not None and (type(window_ms) is not int or window_ms < 0):
        raise ValueError("The attribution window must be a nonnegative integer or None")
    ordered = sorted(events, key=lambda event: (event.notice_ms, event.event_id))
    if len({event.event_id for event in ordered}) != len(ordered):
        raise ValueError("Event IDs must be unique")
    if any(
        right.notice_ms < left.end_ms for left, right in zip(ordered, ordered[1:], strict=False)
    ):
        raise ValueError("Event notice-to-end intervals must not overlap")
    ends = window_ends(ordered, horizon_ms, window_ms=window_ms)
    result: list[Window] = []
    for event in ordered:
        end = ends[event.event_id]
        if not event.notice_ms < end:
            raise ValueError(f"Event {event.event_id} has an empty attribution window")
        clipped = window_ms is not None and end < event.end_ms + window_ms
        result.append(Window(event.event_id, event.notice_ms, end, clipped))
    return tuple(result)


def projected_completion(job: JobSpec, observation: JobObservation, t_ms: int) -> int:
    """``C_j(t)``: the finish time if done by ``t``, else ``t + S_j - P_j(t)``."""
    if observation.job_id != job.job_id:
        raise ValueError("The observation belongs to a different job")
    if not job.submit_ms < t_ms:
        raise ValueError(f"Job {job.job_id} has not been submitted before {t_ms}")
    if observation.finish_ms is not None:
        if observation.finish_ms > t_ms:
            raise ValueError(f"Job {job.job_id} finishes after its observation time")
        return observation.finish_ms
    # A job whose end is exactly at t is still pending at the half-open boundary: it has
    # P = S and no finish time, and its projected completion is t, as in both branches.
    if not 0 <= observation.progress_ms <= job.service_ms:
        raise ValueError(f"Job {job.job_id} has progress outside [0, service]")
    return t_ms + job.service_ms - observation.progress_ms


def _clipped(charge: DirectCharge, start_ms: int, end_ms: int) -> int:
    if charge.kind == "rollback":
        return charge.duration_ms if start_ms <= charge.interval_start_ms < end_ms else 0
    return max(0, min(charge.interval_end_ms, end_ms) - max(charge.interval_start_ms, start_ms))


def ledger_time_ms(
    charges: Iterable[DirectCharge],
    start_ms: int,
    end_ms: int,
    *,
    cause_event_id: int | None = None,
) -> dict[int, int]:
    """Per job, ledger time inside ``[start_ms, end_ms)``, optionally of one cause only.

    Clipping is exact however the engine sliced its charges. ``charges`` must hold
    disjoint slices, such as the emitted charges plus the pending slices read at one later
    observation boundary.
    """
    totals: dict[int, int] = {}
    for charge in charges:
        if cause_event_id is not None and charge.cause_event_id != cause_event_id:
            continue
        amount = _clipped(charge, start_ms, end_ms)
        if amount:
            totals[charge.job_id] = totals.get(charge.job_id, 0) + amount
    return totals


def direct_time_ms(
    curtailed: Iterable[DirectCharge],
    counterfactual: Iterable[DirectCharge],
    start_ms: int,
    end_ms: int,
) -> dict[int, int]:
    """``Ddir(j, e)``: curtailed minus counterfactual ledger time in ``[c_e, T_e)``.

    Charges of every cause count, so an earlier event's charge that event ``e`` prolongs is
    ``e``'s direct time, while one that runs on unchanged in the counterfactual cancels.
    Only nonzero entries are returned; an entry can be negative.
    """
    totals = ledger_time_ms(curtailed, start_ms, end_ms)
    for job_id, amount in ledger_time_ms(counterfactual, start_ms, end_ms).items():
        totals[job_id] = totals.get(job_id, 0) - amount
    return {job_id: amount for job_id, amount in totals.items() if amount}


def _spans(charges: Iterable[DirectCharge], start_ms: int, end_ms: int) -> list[tuple[int, int]]:
    """Sorted, merged interval-charge spans of one job clipped to ``[start_ms, end_ms)``."""
    spans = sorted(
        (max(c.interval_start_ms, start_ms), min(c.interval_end_ms, end_ms))
        for c in charges
        if c.kind != "rollback"
        and max(c.interval_start_ms, start_ms) < min(c.interval_end_ms, end_ms)
    )
    merged: list[tuple[int, int]] = []
    for low, high in spans:
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged


def _overlap(left: list[tuple[int, int]], right: list[tuple[int, int]]) -> int:
    """Total length of the intersection of two sorted, disjoint span lists."""
    total, i, k = 0, 0, 0
    while i < len(left) and k < len(right):
        total += max(0, min(left[i][1], right[k][1]) - max(left[i][0], right[k][0]))
        if left[i][1] <= right[k][1]:
            i += 1
        else:
            k += 1
    return total


def _rollbacks(charges: Iterable[DirectCharge], start_ms: int, end_ms: int) -> dict[int, int]:
    """Lost service by loss time for the rollbacks inside ``[start_ms, end_ms)``."""
    lost: dict[int, int] = {}
    for c in charges:
        if c.kind == "rollback" and start_ms <= c.interval_start_ms < end_ms:
            lost[c.interval_start_ms] = lost.get(c.interval_start_ms, 0) + c.duration_ms
    return lost


def residual_ms(
    charges: Iterable[DirectCharge],
    event_id: int,
    plan: Sequence[Window],
    counterfactual: Mapping[int, Sequence[DirectCharge]],
    horizon_ms: int,
) -> dict[int, int]:
    """``R(j, e)``: event ``e``'s ledger time after ``T_e`` that no later window attributes.

    ``plan`` is every event's window and ``counterfactual`` maps each later event to its
    counterfactual branch's charges. Cause-``e`` time outside every later window counts in
    full. Inside a later window ``e'`` only the time at which ``cf_{e'}`` also holds a
    cause-``e`` charge of the job counts; the rest differs between the branches of ``e'``
    and is ``e'``'s direct time. Only nonzero entries are returned.
    """
    by_event = {window.event_id: window for window in plan}
    own = by_event.get(event_id)
    if own is None or len(by_event) != len(plan):
        raise ValueError(f"The plan must hold event {event_id} once")
    later = [w for w in plan if w.cut_ms >= own.end_ms]
    missing = [w.event_id for w in later if w.event_id not in counterfactual]
    if missing:
        raise ValueError(f"Missing counterfactual charges for later events {missing}")
    curtailed: dict[int, list[DirectCharge]] = {}
    for charge in charges:
        if charge.cause_event_id == event_id:
            curtailed.setdefault(charge.job_id, []).append(charge)
    carried: dict[int, dict[int, list[DirectCharge]]] = {w.event_id: {} for w in later}
    for window in later:
        for charge in counterfactual[window.event_id]:
            if charge.cause_event_id == event_id:
                carried[window.event_id].setdefault(charge.job_id, []).append(charge)
    totals: dict[int, int] = {}
    for job_id, own_charges in curtailed.items():
        after = _spans(own_charges, own.end_ms, horizon_ms)
        amount = sum(high - low for low, high in after)
        amount += sum(_rollbacks(own_charges, own.end_ms, horizon_ms).values())
        for window in later:
            inside = _spans(own_charges, window.cut_ms, window.end_ms)
            shared = carried[window.event_id].get(job_id, [])
            amount -= sum(high - low for low, high in inside)
            amount += _overlap(inside, _spans(shared, window.cut_ms, window.end_ms))
            lost = _rollbacks(own_charges, window.cut_ms, window.end_ms)
            kept = _rollbacks(shared, window.cut_ms, window.end_ms)
            amount -= sum(lost.values())
            amount += sum(min(value, kept.get(time, 0)) for time, value in lost.items())
        if amount:
            totals[job_id] = amount
    return totals


def charges_after_window_gpu_ms(charges: Iterable[DirectCharge], event_id: int, end_ms: int) -> int:
    """GPU-ms of event ``e``'s charges at or after ``T_e``: harm its window does not see.

    The residual ``R`` carries this time into the headline except where a later event's
    counterfactual shows that event prolonged it.
    """
    total = 0
    for charge in charges:
        if charge.cause_event_id != event_id:
            continue
        if charge.kind == "rollback":
            if charge.interval_start_ms >= end_ms:
                total += charge.gpu_ms
        else:
            total += charge.gpus * max(
                0, charge.interval_end_ms - max(charge.interval_start_ms, end_ms)
            )
    return total


def _by_job(observations: Sequence[JobObservation]) -> dict[int, JobObservation]:
    result = {observation.job_id: observation for observation in observations}
    if len(result) != len(observations):
        raise ValueError("Observations must hold one row per job")
    return result


def event_attribution(
    jobs: Sequence[JobSpec],
    window: Window,
    curtailed: Sequence[JobObservation],
    counterfactual: Sequence[JobObservation],
    direct_ms: Mapping[int, int],
    residual_ms: Mapping[int, int],
) -> tuple[AttributionRecord, ...]:
    """``A``, ``Ddir``, ``I`` and ``R`` for every job submitted before ``T_e``, by job ID.

    Both observation sets are read at the same ``run_until(T_e)`` boundary. A job that
    finished before the cut has an identical prefix in both branches, so a difference
    there means the branches did not share their history and the run is rejected.
    """
    curt, counter = _by_job(curtailed), _by_job(counterfactual)
    specs = {job.job_id: job for job in jobs}
    if len(specs) != len(jobs) or curt.keys() != specs.keys() or counter.keys() != specs.keys():
        raise ValueError("Both branches must observe exactly the input jobs")
    unknown = (set(direct_ms) | set(residual_ms)) - {
        job_id for job_id, job in specs.items() if job.submit_ms < window.end_ms
    }
    if unknown:
        raise ValueError(f"Direct time names jobs outside the window: {sorted(unknown)}")
    if any(value < 0 for value in residual_ms.values()):
        raise ValueError("A residual cannot be negative")
    records: list[AttributionRecord] = []
    for job_id in sorted(specs):
        job = specs[job_id]
        if job.submit_ms >= window.end_ms:
            continue
        before, after = curt[job_id], counter[job_id]
        if (before.finish_ms is not None and before.finish_ms <= window.cut_ms) != (
            after.finish_ms is not None and after.finish_ms <= window.cut_ms
        ) or (
            before.finish_ms is not None
            and before.finish_ms <= window.cut_ms
            and before.finish_ms != after.finish_ms
        ):
            raise ValueError(f"Job {job_id} differs between the branches before the cut")
        attributed = projected_completion(job, before, window.end_ms) - projected_completion(
            job, after, window.end_ms
        )
        direct = direct_ms.get(job_id, 0)
        records.append(
            AttributionRecord(
                event_id=window.event_id,
                job_id=job_id,
                tenant=job.tenant,
                window_end_ms=window.end_ms,
                attributed_ms=attributed,
                direct_ms=direct,
                indirect_ms=attributed - direct,
                residual_ms=residual_ms.get(job_id, 0),
            )
        )
    return tuple(records)
