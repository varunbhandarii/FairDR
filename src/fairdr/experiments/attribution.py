"""Event-forked counterfactual attribution of one curtailed run (metrics specification 4).

The curtailed branch is the evaluated run itself. It is advanced in steps: a snapshot at
each notice ``c_e`` and an observation at each window end ``T_e``. Both cuts are
observation-neutral, so the run's records and final digest equal those of an uncut run.
Each counterfactual forks the notice snapshot with event ``e`` dropped and runs to
``T_e``; it keeps only its observations, its charges inside its window and its digest.
Direct time nets the counterfactual's in-window ledger out of the curtailed one, and each
event's residual reads the later windows' counterfactual charges. Nothing here enters a
policy view.

Placebos: in the counterfactual branch, a (job, offset) pair is eligible if the job is
RUNNING with work left at the ``run_until(c_e + offset)`` boundary, for offsets of 0, 5,
..., 90 minutes whose 1 s hold ends by ``T_e``. Each tenant draws up to ``K`` distinct
pairs without replacement from its pairs sorted by job ID and offset; with ``K`` or fewer
it takes them all. Branch ``k`` forks the notice snapshot with the event dropped and holds
every tenant's ``k``-th pair at its own offset; the statistic of tenant ``u`` is
``sum over its jobs of g_j * (C_j^pl(T_e) - C_j^cf(T_e)) - g_held * h``.

Shaken pairs: from the event's end ``d_e`` the curtailed run and the counterfactual are
both free of caps, so the same execution holds can run in both. A (job, offset) pair is
eligible if the job is RUNNING with work left at ``d_e + offset`` in both branches, for
offsets of 0, 5, ..., 90 minutes whose ``SHAKE_MS`` hold ends by ``T_e``. Each tenant draws
up to ``K`` pairs on stream ``shake.pick`` as for placebos; shake ``k`` forks both branches
at ``d_e``, holds every tenant's ``k``-th pair, runs both to ``T_e``, and gives each tenant
its indirect harm ``I_k = A_k - Ddir_k`` between the two shaken forks.

Input shaking (``shake_kind="jitter"``, a sensitivity): shake ``k`` instead moves about
10 percent of the window's arrivals by up to one minute either way (stream
``shake.jitter``; arrivals stay inside ``[c_e, T_e)``), reruns the jittered inputs to the
notice, and forks the curtailed and counterfactual branches from there. Arrivals before
the notice are unchanged, so the prefix is the same as the evaluated run's.

Dose-matched placebos (a specificity diagnostic): a tenant's matched dose is the mean of
its jobs' positive direct times at the event (``matched_hold_ms``). Its eligible pairs are
those of the 1 s placebos whose hold of that dose ends by ``T_e``, drawn on stream
``dose.pick``. Branch ``k`` forks the notice snapshot with the event dropped and holds every
tenant's ``k``-th pair for that tenant's own dose; the statistic is the placebo statistic
with the dose in place of 1 s. Tenants hold disjoint nodes and the counterfactual has no
cap inside the window, so holds of different tenants do not interact.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from fairdr.config import RunConfig
from fairdr.core import engine
from fairdr.core.engine import EngineInputs
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.metrics.api import (
    AttributionRecord,
    DosePlaceboRecord,
    PlaceboRecord,
    ShakeRecord,
    WaitingRecord,
)
from fairdr.metrics.attribution import (
    Window,
    charges_after_window_gpu_ms,
    direct_time_ms,
    event_attribution,
    projected_completion,
    residual_ms,
    windows,
)
from fairdr.metrics.core import WINDOW_MS, all_charges
from fairdr.metrics.placebo import (
    HOLD_MS,
    HOLD_OFFSET_MAX_MS,
    HOLD_OFFSET_STEP_MS,
    PLACEBO_K,
    SHAKE_K,
    SHAKE_MS,
    matched_hold_ms,
)
from fairdr.metrics.window import waiting_records
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import (
    DirectCharge,
    JobObservation,
    JobState,
    Perturbation,
    SimRecords,
)
from fairdr.policies.api import CurtailmentPolicy
from fairdr.rng import DrawKey, uniform_int

PLACEBO_STREAM = "placebo.pick"
SHAKE_STREAM = "shake.pick"
DOSE_STREAM = "dose.pick"
JITTER_STREAM = "shake.jitter"
JITTER_MS = 60_000
"""Arrival jitter of input shaking: up to one minute either way."""
SHAKE_KINDS = ("hold", "jitter")


@dataclass(frozen=True, slots=True)
class EventWindowResult:
    """One event's window, its charges after the window, and its branch digests.

    ``after_window_gpu_ms`` is the event's own charge time after ``T_e`` in GPU-ms; the
    rows' residuals carry it into the headline except where a later event prolonged it.
    ``eligible_pairs`` counts each tenant's eligible (job, offset) pairs, in tenant
    UTF-8 order; ``placebo_digests`` holds one digest per placebo branch, in branch order.
    """

    window: Window
    after_window_gpu_ms: int
    counterfactual_digest: bytes
    eligible_pairs: tuple[tuple[str, int], ...] = ()
    placebo_digests: tuple[bytes, ...] = ()
    shaken_pairs: tuple[tuple[str, int], ...] = ()
    shake_digests: tuple[tuple[bytes, bytes], ...] = ()


@dataclass(frozen=True, slots=True)
class AttributionResult:
    """Per-event attribution with the curtailed run's complete output at the horizon.

    ``attributions`` is sorted by (event notice order, job ID). ``records``,
    ``observations`` and ``final_digest`` are the curtailed run's, read at ``H``.
    ``window_ms`` is ``W`` and ``placebo_k`` the most placebo branches per event;
    ``shake_k`` the most shaken pairs, ``shake_kind`` their kind (60 s holds or arrival
    jitter), and ``placebo_hold_ms`` the placebo hold length.
    ``waiting`` holds each event's per-tenant waiting-GPU step functions over its window
    in both branches (``fairdr.metrics.window``). ``dose_k`` is the most dose-matched
    placebo branches per event and ``dose_placebos`` their statistics.
    """

    window_ms: int | None
    placebo_k: int
    windows: tuple[EventWindowResult, ...]
    attributions: tuple[AttributionRecord, ...]
    records: SimRecords
    observations: tuple[JobObservation, ...]
    final_digest: bytes
    placebos: tuple[PlaceboRecord, ...] = ()
    waiting: tuple[WaitingRecord, ...] = ()
    shake_k: int = 0
    shakes: tuple[ShakeRecord, ...] = ()
    placebo_hold_ms: int = HOLD_MS
    shake_kind: str = "hold"
    dose_k: int = 0
    dose_placebos: tuple[DosePlaceboRecord, ...] = ()


@dataclass(frozen=True, slots=True)
class _Cut:
    window: Window
    snapshot: engine.Snapshot
    curtailed: tuple[JobObservation, ...]
    anchor_ms: int = 0
    end_snapshot: engine.Snapshot | None = None
    running: tuple[tuple[int, frozenset[int]], ...] = ()


def draw_pairs(
    pairs: Sequence[tuple[int, int]],
    k: int,
    *,
    root_seed: int,
    event_id: int,
    tenant: str,
    stream: str = PLACEBO_STREAM,
) -> tuple[tuple[int, int], ...]:
    """Up to ``k`` distinct (job, offset) pairs, drawn without replacement.

    Pick ``i`` takes index ``int.from_bytes(sha256(key)[:8], "big") mod |remaining|`` of
    the remaining pairs sorted by job ID and offset, with key stream ``placebo.pick`` and
    entity ``e<event_id>:<tenant>:k<i>``. With ``k`` or fewer pairs, all are taken in order.
    """
    remaining = sorted(set(pairs))
    if len(remaining) != len(pairs):
        raise ValueError("Placebo pairs must be distinct")
    if len(remaining) <= k:
        return tuple(remaining)
    picked: list[tuple[int, int]] = []
    for index in range(k):
        key = DrawKey(root_seed, stream, f"e{event_id}:{tenant}:k{index}", 0)
        picked.append(remaining.pop(uniform_int(key, 0, len(remaining) - 1)))
    return tuple(picked)


def _completions(
    jobs: Sequence[JobSpec], observations: Sequence[JobObservation], end_ms: int
) -> dict[int, int]:
    seen = {observation.job_id: observation for observation in observations}
    return {
        job.job_id: projected_completion(job, seen[job.job_id], end_ms)
        for job in jobs
        if job.submit_ms < end_ms
    }


def running_jobs(inputs: EngineInputs, sim: engine.Sim) -> frozenset[int]:
    """The jobs RUNNING with work left at the current boundary."""
    specs = {job.job_id: job for job in inputs.jobs}
    return frozenset(
        observation.job_id
        for observation in engine.observe_jobs(sim)
        if observation.state is JobState.RUNNING
        and observation.progress_ms < specs[observation.job_id].service_ms
    )


def _placebo_offsets(window: Window, hold_ms: int) -> list[int]:
    last = window.end_ms - window.cut_ms - hold_ms
    return list(range(0, min(HOLD_OFFSET_MAX_MS, last) + 1, HOLD_OFFSET_STEP_MS))


def _shake_offsets(anchor_ms: int, end_ms: int) -> list[int]:
    last = end_ms - anchor_ms - SHAKE_MS
    return list(range(0, min(HOLD_OFFSET_MAX_MS, last) + 1, HOLD_OFFSET_STEP_MS))


def _tenant_names(inputs: EngineInputs) -> list[str]:
    return sorted((tenant.tenant for tenant in inputs.tenants), key=lambda name: name.encode())


def _placebos(
    inputs: EngineInputs,
    cut: _Cut,
    pairs: dict[str, list[tuple[int, int]]],
    base: dict[int, int],
    k: int,
    root_seed: int,
    hold_ms: int,
) -> tuple[tuple[PlaceboRecord, ...], tuple[bytes, ...]]:
    """Run the placebo branches for pairs found in the counterfactual branch."""
    window = cut.window
    specs = {job.job_id: job for job in inputs.jobs}
    tenants = _tenant_names(inputs)
    picks = {
        name: draw_pairs(pairs[name], k, root_seed=root_seed, event_id=window.event_id, tenant=name)
        for name in tenants
    }
    records: list[PlaceboRecord] = []
    digests: list[bytes] = []
    for index in range(max((len(chosen) for chosen in picks.values()), default=0)):
        held = [(name, *picks[name][index]) for name in tenants if index < len(picks[name])]
        perturb = Perturbation(
            tuple(job_id for _, job_id, _ in held),
            hold_ms,
            "execution_hold",
            start_offsets_ms=tuple(offset for _, _, offset in held),
        )
        placebo = engine.fork(cut.snapshot, drop_event=window.event_id, perturb=perturb)
        engine.run_until(placebo, window.end_ms)
        moved = _completions(inputs.jobs, engine.observe_jobs(placebo), window.end_ms)
        lag: dict[str, int] = dict.fromkeys(tenants, 0)
        for job_id, completion in moved.items():
            lag[specs[job_id].tenant] += specs[job_id].gpus * (completion - base[job_id])
        for name, job_id, offset in held:
            statistic = lag[name] - specs[job_id].gpus * hold_ms
            records.append(PlaceboRecord(window.event_id, name, index, job_id, statistic, offset))
        digests.append(engine.digest(placebo))
    return tuple(records), tuple(digests)


def _dose_placebos(
    inputs: EngineInputs,
    cut: _Cut,
    running: dict[int, frozenset[int]],
    holds: dict[str, int],
    base: dict[int, int],
    k: int,
    root_seed: int,
) -> tuple[DosePlaceboRecord, ...]:
    """Run the dose-matched placebo branches: each tenant's job held for its own dose."""
    window = cut.window
    specs = {job.job_id: job for job in inputs.jobs}
    tenants = [name for name in _tenant_names(inputs) if name in holds]
    length = window.end_ms - window.cut_ms
    picks = {
        name: draw_pairs(
            [
                (job_id, offset)
                for offset, active in sorted(running.items())
                if offset + holds[name] <= length
                for job_id in sorted(active)
                if specs[job_id].tenant == name
            ],
            k,
            root_seed=root_seed,
            event_id=window.event_id,
            tenant=name,
            stream=DOSE_STREAM,
        )
        for name in tenants
    }
    records: list[DosePlaceboRecord] = []
    for index in range(max((len(chosen) for chosen in picks.values()), default=0)):
        held = [(name, *picks[name][index]) for name in tenants if index < len(picks[name])]
        placebo: engine.Sim | None = None
        for name, job_id, offset in held:
            # Holds of different lengths are stacked one fork at a time on the same instant.
            perturb = Perturbation(
                (job_id,), holds[name], "execution_hold", start_offsets_ms=(offset,)
            )
            placebo = (
                engine.fork(cut.snapshot, drop_event=window.event_id, perturb=perturb)
                if placebo is None
                else engine.fork(engine.snapshot(placebo), perturb=perturb)
            )
        assert placebo is not None
        engine.run_until(placebo, window.end_ms)
        moved = _completions(inputs.jobs, engine.observe_jobs(placebo), window.end_ms)
        lag: dict[str, int] = dict.fromkeys(tenants, 0)
        for job_id, completion in moved.items():
            if specs[job_id].tenant in lag:
                lag[specs[job_id].tenant] += specs[job_id].gpus * (completion - base[job_id])
        for name, job_id, offset in held:
            statistic = lag[name] - specs[job_id].gpus * holds[name]
            records.append(
                DosePlaceboRecord(
                    window.event_id, name, index, job_id, statistic, offset, holds[name]
                )
            )
    return tuple(records)


def indirect_by_tenant(
    inputs: EngineInputs,
    window: Window,
    curtailed: engine.Sim,
    counterfactual: engine.Sim,
) -> dict[str, int]:
    """Each tenant's ``I = A - Ddir`` between two branches observed at ``T_e``."""
    specs = {job.job_id: job for job in inputs.jobs}
    observed = (engine.observe_jobs(curtailed), engine.observe_jobs(counterfactual))
    late = _completions(inputs.jobs, observed[0], window.end_ms)
    early = _completions(inputs.jobs, observed[1], window.end_ms)
    direct = direct_time_ms(
        all_charges(engine.records(curtailed), observed[0]),
        all_charges(engine.records(counterfactual), observed[1]),
        window.cut_ms,
        window.end_ms,
    )
    indirect = dict.fromkeys(_tenant_names(inputs), 0)
    for job_id, completion in late.items():
        job = specs[job_id]
        indirect[job.tenant] += job.gpus * (completion - early[job_id] - direct.get(job_id, 0))
    return indirect


def _shakes(
    inputs: EngineInputs,
    cut: _Cut,
    counterfactual_end: engine.Snapshot,
    counterfactual_running: dict[int, frozenset[int]],
    k: int,
    root_seed: int,
) -> tuple[tuple[tuple[str, int], ...], tuple[ShakeRecord, ...], tuple[tuple[bytes, bytes], ...]]:
    """Run the shaken pairs of branches from the event's end."""
    window = cut.window
    assert cut.end_snapshot is not None
    specs = {job.job_id: job for job in inputs.jobs}
    tenants = _tenant_names(inputs)
    pairs: dict[str, list[tuple[int, int]]] = {name: [] for name in tenants}
    for offset, running in cut.running:
        for job_id in sorted(running & counterfactual_running[offset]):
            pairs[specs[job_id].tenant].append((job_id, offset))
    picks = {
        name: draw_pairs(
            pairs[name],
            k,
            root_seed=root_seed,
            event_id=window.event_id,
            tenant=name,
            stream=SHAKE_STREAM,
        )
        for name in tenants
    }
    records: list[ShakeRecord] = []
    digests: list[tuple[bytes, bytes]] = []
    for index in range(max((len(chosen) for chosen in picks.values()), default=0)):
        held = [(name, *picks[name][index]) for name in tenants if index < len(picks[name])]
        perturb = Perturbation(
            tuple(job_id for _, job_id, _ in held),
            SHAKE_MS,
            "execution_hold",
            start_offsets_ms=tuple(offset for _, _, offset in held),
        )
        curtailed = engine.run_until(engine.fork(cut.end_snapshot, perturb=perturb), window.end_ms)
        counterfactual = engine.run_until(
            engine.fork(counterfactual_end, perturb=perturb), window.end_ms
        )
        indirect = indirect_by_tenant(inputs, window, curtailed, counterfactual)
        for name, job_id, offset in held:
            records.append(
                ShakeRecord(
                    window.event_id, name, index, job_id, cut.anchor_ms + offset, indirect[name]
                )
            )
        digests.append((engine.digest(curtailed), engine.digest(counterfactual)))
    counts = tuple((name, len(pairs[name])) for name in tenants)
    return counts, tuple(records), tuple(digests)


def jittered_inputs(
    inputs: EngineInputs, window: Window, root_seed: int, branch: int
) -> EngineInputs:
    """Shake ``branch``'s inputs: move about 10 percent of the window's arrivals.

    For each job arriving in ``[c_e, T_e)``, draws on ``shake.jitter`` with entity
    ``e<event_id>:k<branch>:j<job_id>`` select it when a uniform integer on ``[0, 9]`` is 0
    (index 0) and give its shift, uniform on ``[-JITTER_MS, JITTER_MS]`` (index 1); the new
    arrival is clipped to ``[c_e, T_e - 1]``.
    """
    jobs: list[JobSpec] = []
    for job in inputs.jobs:
        if window.cut_ms <= job.submit_ms < window.end_ms:
            entity = f"e{window.event_id}:k{branch}:j{job.job_id}"
            if uniform_int(DrawKey(root_seed, JITTER_STREAM, entity, 0), 0, 9) == 0:
                shift = uniform_int(
                    DrawKey(root_seed, JITTER_STREAM, entity, 1), -JITTER_MS, JITTER_MS
                )
                submit = min(max(job.submit_ms + shift, window.cut_ms), window.end_ms - 1)
                job = replace(job, submit_ms=submit)
        jobs.append(job)
    return replace(inputs, jobs=tuple(sorted(jobs, key=lambda job: (job.submit_ms, job.job_id))))


def _jitter_shakes(
    inputs: EngineInputs,
    policy: CurtailmentPolicy[Any],
    window: Window,
    k: int,
    root_seed: int,
) -> tuple[tuple[ShakeRecord, ...], tuple[tuple[bytes, bytes], ...]]:
    """Input shakes: each tenant's I between jittered curtailed and counterfactual forks."""
    records: list[ShakeRecord] = []
    digests: list[tuple[bytes, bytes]] = []
    for index in range(k):
        jittered = jittered_inputs(inputs, window, root_seed, index)
        sim = engine.run_until(engine.create_sim(jittered, policy), window.cut_ms)
        snap = engine.snapshot(sim)
        curtailed = engine.run_until(engine.fork(snap), window.end_ms)
        counterfactual = engine.run_until(
            engine.fork(snap, drop_event=window.event_id), window.end_ms
        )
        indirect = indirect_by_tenant(jittered, window, curtailed, counterfactual)
        for name in _tenant_names(inputs):
            records.append(
                ShakeRecord(window.event_id, name, index, -1, window.cut_ms, indirect[name])
            )
        digests.append((engine.digest(curtailed), engine.digest(counterfactual)))
    return tuple(records), tuple(digests)


def run_attribution(
    inputs: EngineInputs,
    policy: CurtailmentPolicy[Any],
    *,
    window_ms: int | None = WINDOW_MS,
    placebos: int = 0,
    shakes: int = 0,
    root_seed: int | None = None,
    placebo_hold_ms: int = HOLD_MS,
    shake_kind: str = "hold",
    dose_placebos: int = 0,
) -> AttributionResult:
    """Run the curtailed branch to ``H`` and, per event, a counterfactual, its placebos and
    its shaken pairs.

    ``placebos`` and ``shakes`` are the most placebo branches and shaken pairs per event,
    each at most 19; 0 runs none. ``root_seed`` keys the picks, must be the run's own root
    seed, and is required whenever either runs. ``placebo_hold_ms`` is the placebo hold
    length, 1 s unless a diagnostic varies it. ``shake_kind`` is ``hold`` (60 s holds from
    the event's end, the gate's default) or ``jitter`` (arrival jitter, a sensitivity).
    ``dose_placebos`` is the most dose-matched placebo branches per event, at most 19.
    """
    if shake_kind not in SHAKE_KINDS:
        raise ValueError(f"Unknown shake kind {shake_kind!r}; use one of {SHAKE_KINDS}")
    if type(placebos) is not int or not 0 <= placebos <= PLACEBO_K:
        raise ValueError(f"The placebo count must be an integer from 0 to {PLACEBO_K}")
    if type(shakes) is not int or not 0 <= shakes <= SHAKE_K:
        raise ValueError(f"The shake count must be an integer from 0 to {SHAKE_K}")
    if type(dose_placebos) is not int or not 0 <= dose_placebos <= PLACEBO_K:
        raise ValueError(f"The dose placebo count must be an integer from 0 to {PLACEBO_K}")
    if (placebos or shakes or dose_placebos) and root_seed is None:
        raise ValueError("Placebo and shake picks need the run's root seed")
    if type(placebo_hold_ms) is not int or placebo_hold_ms <= 0:
        raise ValueError("The placebo hold must be a positive integer")
    plan = windows(inputs.events, inputs.horizon_ms, window_ms)
    event_ends = {event.event_id: event.end_ms for event in inputs.events}
    sim = engine.create_sim(inputs, policy)
    cuts: list[_Cut] = []
    for window in plan:
        engine.run_until(sim, window.cut_ms)
        snap = engine.snapshot(sim)
        anchor = min(event_ends[window.event_id], window.end_ms)
        end_snapshot: engine.Snapshot | None = None
        running: list[tuple[int, frozenset[int]]] = []
        if shakes and shake_kind == "hold":
            engine.run_until(sim, anchor)
            end_snapshot = engine.snapshot(sim)
            for offset in _shake_offsets(anchor, window.end_ms):
                engine.run_until(sim, anchor + offset)
                running.append((offset, running_jobs(inputs, sim)))
        engine.run_until(sim, window.end_ms)
        cuts.append(
            _Cut(window, snap, engine.observe_jobs(sim), anchor, end_snapshot, tuple(running))
        )
    engine.run_until(sim, inputs.horizon_ms)
    log = engine.records(sim)
    observations = engine.observe_jobs(sim)
    # Emitted charges plus the slices still pending at H are disjoint and complete, so
    # clipping them to each window is exact however the engine sliced its charges.
    charges = all_charges(log, observations)

    observed: dict[int, tuple[JobObservation, ...]] = {}
    carried: dict[int, tuple[DirectCharge, ...]] = {}
    waiting: list[WaitingRecord] = []
    digests: dict[int, bytes] = {}
    counts: dict[int, tuple[tuple[str, int], ...]] = {}
    placebo_digests: dict[int, tuple[bytes, ...]] = {}
    placebo_records: list[PlaceboRecord] = []
    shaken_counts: dict[int, tuple[tuple[str, int], ...]] = {}
    shake_digests: dict[int, tuple[tuple[bytes, bytes], ...]] = {}
    shake_records: list[ShakeRecord] = []
    dose_records: list[DosePlaceboRecord] = []
    for cut in cuts:
        window = cut.window
        branch = engine.fork(cut.snapshot, drop_event=window.event_id)
        specs = {job.job_id: job for job in inputs.jobs}
        placebo_times = (
            {window.cut_ms + offset for offset in _placebo_offsets(window, placebo_hold_ms)}
            if placebos
            else set()
        )
        holds = shakes and shake_kind == "hold"
        shake_times = {cut.anchor_ms + offset for offset, _ in cut.running} if holds else set()
        dose_times = (
            {window.cut_ms + offset for offset in _placebo_offsets(window, HOLD_MS)}
            if dose_placebos
            else set()
        )
        dose_running: dict[int, frozenset[int]] = {}
        pairs: dict[str, list[tuple[int, int]]] = {name: [] for name in _tenant_names(inputs)}
        counterfactual_running: dict[int, frozenset[int]] = {}
        counterfactual_end: engine.Snapshot | None = None
        stops = placebo_times | shake_times | dose_times | ({cut.anchor_ms} if holds else set())
        for time_ms in sorted(stops):
            engine.run_until(branch, time_ms)
            if holds and time_ms == cut.anchor_ms:
                counterfactual_end = engine.snapshot(branch)
            if time_ms in placebo_times or time_ms in shake_times or time_ms in dose_times:
                active = running_jobs(inputs, branch)
                if time_ms in dose_times:
                    dose_running[time_ms - window.cut_ms] = active
                if time_ms in placebo_times:
                    for job_id in sorted(active):
                        pairs[specs[job_id].tenant].append((job_id, time_ms - window.cut_ms))
                if time_ms in shake_times:
                    counterfactual_running[time_ms - cut.anchor_ms] = active
        engine.run_until(branch, window.end_ms)
        observed[window.event_id] = engine.observe_jobs(branch)
        counts[window.event_id] = ()
        placebo_digests[window.event_id] = ()
        shaken_counts[window.event_id] = ()
        shake_digests[window.event_id] = ()
        if placebos and root_seed is not None:
            base = _completions(inputs.jobs, observed[window.event_id], window.end_ms)
            records, branch_digests = _placebos(
                inputs, cut, pairs, base, placebos, root_seed, placebo_hold_ms
            )
            counts[window.event_id] = tuple((name, len(pairs[name])) for name in pairs)
            placebo_digests[window.event_id] = branch_digests
            placebo_records.extend(records)
        if shakes and shake_kind == "jitter" and root_seed is not None:
            records_jittered, jitter_digests = _jitter_shakes(
                inputs, policy, window, shakes, root_seed
            )
            shaken_counts[window.event_id] = tuple((name, shakes) for name in _tenant_names(inputs))
            shake_digests[window.event_id] = jitter_digests
            shake_records.extend(records_jittered)
        if holds and root_seed is not None and counterfactual_end is not None:
            found, records_shaken, pair_digests = _shakes(
                inputs, cut, counterfactual_end, counterfactual_running, shakes, root_seed
            )
            shaken_counts[window.event_id] = found
            shake_digests[window.event_id] = pair_digests
            shake_records.extend(records_shaken)
        branch_records = engine.records(branch)
        branch_charges = all_charges(branch_records, observed[window.event_id])
        carried[window.event_id] = _inside(branch_charges, window)
        if dose_placebos and root_seed is not None:
            direct = direct_time_ms(charges, carried[window.event_id], window.cut_ms, window.end_ms)
            by_tenant: dict[str, list[int]] = {}
            for job in inputs.jobs:
                if job.submit_ms < window.end_ms:
                    by_tenant.setdefault(job.tenant, []).append(direct.get(job.job_id, 0))
            doses = {name: matched_hold_ms(values) for name, values in by_tenant.items()}
            dose_records.extend(
                _dose_placebos(
                    inputs,
                    cut,
                    dose_running,
                    {name: hold for name, hold in doses.items() if hold is not None},
                    _completions(inputs.jobs, observed[window.event_id], window.end_ms),
                    dose_placebos,
                    root_seed,
                )
            )
        for name, transitions, ledger in (
            ("curtailed", log.transitions, charges),
            ("counterfactual", branch_records.transitions, branch_charges),
        ):
            waiting.extend(
                waiting_records(
                    window.event_id,
                    name,
                    inputs.jobs,
                    transitions,
                    ledger,
                    window.cut_ms,
                    window.end_ms,
                )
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
                counts[window.event_id],
                placebo_digests[window.event_id],
                shaken_counts[window.event_id],
                shake_digests[window.event_id],
            )
        )
    return AttributionResult(
        window_ms,
        placebos,
        tuple(results),
        tuple(attributions),
        log,
        observations,
        engine.digest(sim),
        tuple(placebo_records),
        tuple(waiting),
        shakes,
        tuple(shake_records),
        placebo_hold_ms,
        shake_kind,
        dose_placebos,
        tuple(dose_records),
    )


def attribute(
    config: RunConfig,
    jobs: Sequence[JobSpec],
    events: Sequence[CurtailmentEvent],
    *,
    placebos: int = PLACEBO_K,
    shakes: int = SHAKE_K,
) -> AttributionResult:
    """Build the configured run and attribute it over its configured window, keying the
    picks by its root seed."""
    inputs = build_engine_inputs(config, jobs, events)
    policy = build_policy(config, inputs.tenants, config.root_seed, inputs.events)
    return run_attribution(
        inputs,
        policy,
        window_ms=config.attribution.window_ms,
        placebos=placebos,
        shakes=shakes,
        root_seed=config.root_seed,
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
