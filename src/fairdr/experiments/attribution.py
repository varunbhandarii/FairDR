"""Event-forked counterfactual attribution of one curtailed run (metrics specification 4).

The curtailed branch is the evaluated run itself. It is advanced in steps: a snapshot at
each notice ``c_e`` and an observation at each window end ``T_e``. Both cuts are
observation-neutral, so the run's records and final digest equal those of an uncut run.
Each counterfactual forks the notice snapshot with event ``e`` dropped and runs to
``T_e``; it keeps only its observations, its charges inside its window and its digest.
Direct time nets the counterfactual's in-window ledger out of the curtailed one, and each
event's residual reads the later windows' counterfactual charges. Nothing here enters a
policy view.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.metrics.api import AttributionRecord
from fairdr.metrics.attribution import (
    Window,
    charges_after_window_gpu_ms,
    direct_time_ms,
    event_attribution,
    residual_ms,
    windows,
)
from fairdr.metrics.core import WINDOW_MS, all_charges
from fairdr.model.records import DirectCharge, JobObservation, SimRecords
from fairdr.policies.api import CurtailmentPolicy


@dataclass(frozen=True, slots=True)
class EventWindowResult:
    """One event's window, its charges after the window, and its counterfactual digest.

    ``after_window_gpu_ms`` is the event's own charge time after ``T_e`` in GPU-ms; the
    rows' residuals carry it into the headline except where a later event prolonged it.
    """

    window: Window
    after_window_gpu_ms: int
    counterfactual_digest: bytes


@dataclass(frozen=True, slots=True)
class AttributionResult:
    """Per-event attribution with the curtailed run's complete output at the horizon.

    ``attributions`` is sorted by (event notice order, job ID). ``records``,
    ``observations`` and ``final_digest`` are the curtailed run's, read at ``H``.
    """

    windows: tuple[EventWindowResult, ...]
    attributions: tuple[AttributionRecord, ...]
    records: SimRecords
    observations: tuple[JobObservation, ...]
    final_digest: bytes


@dataclass(frozen=True, slots=True)
class _Cut:
    window: Window
    snapshot: engine.Snapshot
    curtailed: tuple[JobObservation, ...]


def run_attribution(
    inputs: EngineInputs,
    policy: CurtailmentPolicy[Any],
    *,
    window_ms: int = WINDOW_MS,
) -> AttributionResult:
    """Run the curtailed branch to ``H`` and one counterfactual branch per event."""
    plan = windows(inputs.events, inputs.horizon_ms, window_ms)
    sim = engine.create_sim(inputs, policy)
    cuts: list[_Cut] = []
    for window in plan:
        engine.run_until(sim, window.cut_ms)
        snap = engine.snapshot(sim)
        engine.run_until(sim, window.end_ms)
        cuts.append(_Cut(window, snap, engine.observe_jobs(sim)))
    engine.run_until(sim, inputs.horizon_ms)
    log = engine.records(sim)
    observations = engine.observe_jobs(sim)
    # Emitted charges plus the slices still pending at H are disjoint and complete, so
    # clipping them to each window is exact however the engine sliced its charges.
    charges = all_charges(log, observations)

    observed: dict[int, tuple[JobObservation, ...]] = {}
    carried: dict[int, tuple[DirectCharge, ...]] = {}
    digests: dict[int, bytes] = {}
    for cut in cuts:
        window = cut.window
        branch = engine.fork(cut.snapshot, drop_event=window.event_id)
        engine.run_until(branch, window.end_ms)
        observed[window.event_id] = engine.observe_jobs(branch)
        carried[window.event_id] = _inside(
            all_charges(engine.records(branch), observed[window.event_id]), window
        )
        digests[window.event_id] = engine.digest(branch)

    results: list[EventWindowResult] = []
    attributions: list[AttributionRecord] = []
    for cut in cuts:
        window = cut.window
        attributions.extend(
            event_attribution(
                inputs.jobs,
                window,
                cut.curtailed,
                observed[window.event_id],
                direct_time_ms(charges, carried[window.event_id], window.cut_ms, window.end_ms),
                residual_ms(charges, window.event_id, plan, carried, inputs.horizon_ms),
            )
        )
        results.append(
            EventWindowResult(
                window,
                charges_after_window_gpu_ms(charges, window.event_id, window.end_ms),
                digests[window.event_id],
            )
        )
    return AttributionResult(
        tuple(results), tuple(attributions), log, observations, engine.digest(sim)
    )


def _inside(charges: Sequence[DirectCharge], window: Window) -> tuple[DirectCharge, ...]:
    """The charges with ledger time inside the window; the shared prefix is dropped."""
    return tuple(
        charge
        for charge in charges
        if (
            window.cut_ms <= charge.interval_start_ms < window.end_ms
            if charge.kind == "rollback"
            else charge.interval_start_ms < window.end_ms and charge.interval_end_ms > window.cut_ms
        )
    )


def attributions_by_event(
    result: AttributionResult,
) -> dict[int, tuple[AttributionRecord, ...]]:
    """The attribution rows grouped by event ID, each group sorted by job ID."""
    grouped: dict[int, list[AttributionRecord]] = {}
    for record in result.attributions:
        grouped.setdefault(record.event_id, []).append(record)
    return {event_id: tuple(rows) for event_id, rows in sorted(grouped.items())}


def window_checks(result: AttributionResult, exposure: Sequence[int]) -> dict[int, tuple[int, int]]:
    """Per event: GPU-ms of its charges after ``T_e`` and jobs outside ``E`` with ``A != 0``."""
    exposed = frozenset(exposure)
    outside: dict[int, int] = {item.window.event_id: 0 for item in result.windows}
    for record in result.attributions:
        if record.job_id not in exposed and record.attributed_ms != 0:
            outside[record.event_id] += 1
    return {
        item.window.event_id: (item.after_window_gpu_ms, outside[item.window.event_id])
        for item in result.windows
    }
