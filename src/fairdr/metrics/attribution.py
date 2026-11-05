"""Per-event forked attribution from branch observations (metrics specification section 4).

Pure functions of engine output: nothing here runs or reads the engine. For event ``e``
with cut ``c_e`` (its notice) and window end ``T_e``, a job's attributed delay is the
difference of its projected completions in the curtailed and counterfactual branches,
its direct delay is its cause-``e`` charge time clipped to ``[c_e, T_e)``, and indirect
delay is the remainder. All values are integer milliseconds or GPU-milliseconds.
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

    ``clipped`` is true when ``end_ms`` is earlier than the event's end plus ``W``, that is,
    when the next notice or the horizon cut the window short.
    """

    event_id: int
    cut_ms: int
    end_ms: int
    clipped: bool


def windows(
    events: Sequence[CurtailmentEvent], horizon_ms: int, window_ms: int = WINDOW_MS
) -> tuple[Window, ...]:
    """``T_e = min(end_e + W, notice_{e+1}, H)`` with ``c_e = notice_e``, in notice order.

    The ends come from ``window_ends``, which also fixes the exposure set, so the two
    can never disagree. Overlapping notice-to-end intervals and empty windows are rejected.
    """
    if type(window_ms) is not int or window_ms < 0:
        raise ValueError("The attribution window must be a nonnegative integer")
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
        result.append(Window(event.event_id, event.notice_ms, end, end < event.end_ms + window_ms))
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


def direct_time_ms(
    charges: Iterable[DirectCharge], event_id: int, start_ms: int, end_ms: int
) -> dict[int, int]:
    """``Ddir(j, e)`` per job: cause-``e`` charge time inside ``[start_ms, end_ms)``.

    Interval kinds contribute the length of their overlap with the window, which is exact
    however the engine sliced them; a rollback contributes its lost service if its loss
    time lies in the window. ``charges`` must hold disjoint slices, such as the emitted
    charges plus the pending slices read at one later observation boundary.
    """
    totals: dict[int, int] = {}
    for charge in charges:
        if charge.cause_event_id != event_id:
            continue
        if charge.kind == "rollback":
            amount = charge.duration_ms if start_ms <= charge.interval_start_ms < end_ms else 0
        else:
            amount = max(
                0, min(charge.interval_end_ms, end_ms) - max(charge.interval_start_ms, start_ms)
            )
        if amount:
            totals[charge.job_id] = totals.get(charge.job_id, 0) + amount
    return totals


def charges_after_window_gpu_ms(charges: Iterable[DirectCharge], event_id: int, end_ms: int) -> int:
    """GPU-ms of event ``e``'s charges at or after ``T_e``: harm the window does not see."""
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
) -> tuple[AttributionRecord, ...]:
    """``A``, ``Ddir`` and ``I`` for every job submitted before ``T_e``, sorted by job ID.

    Both observation sets are read at the same ``run_until(T_e)`` boundary. A job that
    finished before the cut has an identical prefix in both branches, so a difference
    there means the branches did not share their history and the run is rejected.
    """
    curt, counter = _by_job(curtailed), _by_job(counterfactual)
    specs = {job.job_id: job for job in jobs}
    if len(specs) != len(jobs) or curt.keys() != specs.keys() or counter.keys() != specs.keys():
        raise ValueError("Both branches must observe exactly the input jobs")
    unknown = set(direct_ms) - {
        job_id for job_id, job in specs.items() if job.submit_ms < window.end_ms
    }
    if unknown:
        raise ValueError(f"Direct time names jobs outside the window: {sorted(unknown)}")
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
            )
        )
    return tuple(records)
