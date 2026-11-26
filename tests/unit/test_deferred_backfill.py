"""Backfill behind a DEFERRED head (``engine.deferred_backfill``), solved by hand.

Defaults: 8-GPU nodes, host 560 W, bare idle 30 W, active 240 W per GPU (an occupied slot
adds 210 W, an empty node draws 800 W), a 300 s wake. Each job's service equals its
scheduler estimate unless stated, so the reservations come out exact.

Under ``"blocked"`` (the default) a tenant does not backfill while its head is DEFERRED.
Under ``"reserved"`` the head gets the reservation of a head blocked for resources,
computed as if at its event's end ``E``: the first time ``T >= E`` its gang fits and the
nodes ``N`` it would use then. A later job backfills if it fits on ON nodes now, ends by
``B`` when it uses a node of ``N``, and passes the admission guard; ``B`` is ``T``, or
``T`` less the wake time when ``N`` holds an OFF node.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import ValidationError

from fairdr.config import EngineConfig, RunConfig, SweepConfig
from fairdr.core import engine
from fairdr.core.engine import (
    EngineInputs,
    InvalidInputError,
    create_sim,
    digest,
    observe_jobs,
    records,
    run_until,
)
from fairdr.core.invariants import check
from fairdr.experiments.headline import find_reference
from fairdr.experiments.identity import canonical_config, make_run_identity, sweep_digest
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.metrics.stored import StoredRun
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobState, SimRecords, TransitionReason
from fairdr.policies.api import Defer, Resume
from fairdr.policies.backfill import deferred_reservation
from fairdr.policies.common import _blocked_head
from tests.fixtures.engine_cases import DEFAULT_POWER, Scripted, inputs, job

POWER = replace(DEFAULT_POWER, drain_empty_nodes=False)


def _job(
    job_id: int, gpus: int, service_ms: int, submit_ms: int = 0, estimate_ms: int | None = None
) -> JobSpec:
    spec = job(job_id, "A", submit_ms=submit_ms, service_ms=service_ms, gpus=gpus)
    return replace(spec, scheduler_estimate_ms=service_ms if estimate_ms is None else estimate_ms)


def _sim(scenario: EngineInputs, mode: str, policy: Scripted | None = None) -> engine.Sim:
    return create_sim(
        replace(scenario, dispatch="easy", deferred_backfill=mode), policy or Scripted()
    )


def _starts(scenario: EngineInputs, mode: str, policy: Scripted | None = None) -> dict:
    sim = _sim(scenario, mode, policy)
    run_until(sim, scenario.horizon_ms)
    check(sim)
    assert records(sim).violations == ()
    return {obs.job_id: obs.first_start_ms for obs in observe_jobs(sim)}


def _shadow(sim: engine.Sim, job_id: int) -> tuple[int, frozenset[int], int] | None:
    """The deferred head's ``(T, N, B)`` from the engine, checked against the policy view."""
    index = sim._job_index[job_id]
    assert engine._state(sim, index) is JobState.DEFERRED
    assert engine._waiting_head(sim, sim._jobs[index].tenant) == index
    shadow = engine._deferred_reservation(sim, index)
    assert deferred_reservation(engine._view(sim), job_id) == shadow
    return None if shadow is None else (shadow.start_ms, shadow.nodes, shadow.bound_ms)


# A wide head deferred because the wake it needs fails the cap (draining on).
#
# Tenant A owns nodes 0 to 4. L (7 GPUs, 2,000 s) runs on node 0, leaving one slot. The
# cap (notice 10 s, active 20-1,000 s, 3,800 W) finds 2,270 + 4 x 800 = 5,470 W and drains
# nodes 4, 3 and 2, down to 3,070 W; node 1 stays ON and empty. H (32 GPUs, 60 s) arrives at
# 100 s: four whole nodes need nodes 2-4 woken, and 3,070 + 3 x 800 W fails the cap, so H is
# cap-deferred. Its reservation, as if at E = 1,000 s: OFF nodes free from 1,300 s, so
# T = 1,300 s on N = {1, 2, 3, 4}. N holds OFF nodes, which H can wake only once node 1 is
# free, so a job on node 1 must end by B = T - 300 s = E.
#
# Under "reserved": S1 (1 GPU, 30 s, at 110 s) takes node 0's last slot (off N; 3,280 W).
# S2 (2 GPUs, 2,000 s, at 120 s) fits only node 1, which is in N, and would hold it past
# B: refused, though 3,700 W would pass the guard. S3 (2 GPUs, 60 s, at 130 s) fits node 1
# and ends by B: it starts (3,700 W). At E node 1 is free again, and H wakes nodes 2-4 with
# node 1 reserved: it starts at 1,300 s = T. S2 waits for node 1 until H ends.
#
# Under "blocked": nothing backfills behind H until E. Then H's wake reserves node 1, S1
# takes node 0's slot at E, and S2 and S3 wait for H to end at 1,360 s.
WIDE = inputs(
    (
        _job(1, 7, 2_000_000),
        _job(2, 32, 60_000, submit_ms=100_000),
        _job(3, 1, 30_000, submit_ms=110_000),
        _job(4, 2, 2_000_000, submit_ms=120_000),
        _job(5, 2, 60_000, submit_ms=130_000),
    ),
    {"A": (0, 1, 2, 3, 4)},
    events=(CurtailmentEvent(1, 10_000, 20_000, 1_000_000, 3_800),),
    horizon_ms=5_000_000,
)


def test_short_jobs_backfill_behind_a_cap_deferred_wide_head_only_when_reserved() -> None:
    assert _starts(WIDE, "blocked") == {
        1: 0,
        2: 1_300_000,
        3: 1_000_000,
        4: 1_360_000,
        5: 1_360_000,
    }
    assert _starts(WIDE, "reserved") == {1: 0, 2: 1_300_000, 3: 110_000, 4: 1_360_000, 5: 130_000}


def test_the_wide_head_reservation_and_the_refused_long_job() -> None:
    sim = _sim(WIDE, "reserved")
    run_until(sim, 125_000)
    deferred = [r for r in records(sim).transitions if r.job_id == 2 and r.state_after]
    assert (deferred[-1].time_ms, deferred[-1].reason) == (100_000, TransitionReason.CAP_DEFERRED)
    assert _shadow(sim, 2) == (1_300_000, frozenset({1, 2, 3, 4}), 1_000_000)
    # S2 left no record: a refused candidate is passed over silently.
    assert [r.reason for r in records(sim).transitions if r.job_id == 4] == [
        TransitionReason.ARRIVED
    ]
    run_until(sim, WIDE.horizon_ms)
    assert observe_jobs(sim)[1].first_start_ms == 1_300_000


def _wide_with_s2(service_ms: int) -> EngineInputs:
    jobs = tuple(
        _job(4, 2, service_ms, submit_ms=120_000) if spec.job_id == 4 else spec
        for spec in WIDE.jobs
    )
    return replace(WIDE, jobs=jobs)


def test_a_job_on_the_reserved_nodes_must_end_before_the_head_wakes_them() -> None:
    # S2 of 880 s ends at B = E exactly, so it backfills on node 1 at 120 s (3,700 W). S3
    # would then reach 4,120 W: the cap refuses it, and it starts on node 1 when H ends.
    assert _starts(_wide_with_s2(880_000), "reserved") == {
        1: 0,
        2: 1_300_000,
        3: 110_000,
        4: 120_000,
        5: 1_360_000,
    }
    # S2 of 1,180 s would end by T but after B: on node 1 at E it would stop H from waking
    # nodes 2-4 until 1,300 s, and H would start at 1,600 s. It is refused, as in WIDE.
    assert _starts(_wide_with_s2(1_180_000), "reserved") == {
        1: 0,
        2: 1_300_000,
        3: 110_000,
        4: 1_360_000,
        5: 130_000,
    }


# A head over the power guard (draining off). Node 0: J1 (4 GPUs, 100 s); node 1: J2 (8
# GPUs, 200 s). The cap is announced at 1.5 s (active 60-400 s, 4,500 W). At 100 s H (8 GPUs)
# fits node 0 but 3,280 + 1,680 W fails the cap: it is cap-deferred, with T = 400 s on
# N = {0}. Under "reserved", J4 (2 GPUs, 50 s) fits node 0, ends by T and reaches 3,700 W:
# it starts at once. H starts when J2 ends at 200 s (3,280 W), before T.
OVER_GUARD = inputs(
    (
        _job(1, 4, 100_000),
        _job(2, 8, 200_000),
        _job(3, 8, 50_000, submit_ms=1_000),
        _job(4, 2, 50_000, submit_ms=2_000),
        _job(5, 1, 30_000, submit_ms=3_000),
    ),
    {"A": (0, 1)},
    events=(CurtailmentEvent(1, 1_500, 60_000, 400_000, 4_500),),
    power=POWER,
    horizon_ms=1_000_000,
)


def test_backfill_behind_a_head_over_the_power_guard() -> None:
    assert _starts(OVER_GUARD, "blocked") == {1: 0, 2: 0, 3: 200_000, 4: 200_000, 5: 3_000}
    assert _starts(OVER_GUARD, "reserved") == {1: 0, 2: 0, 3: 200_000, 4: 100_000, 5: 3_000}
    sim = _sim(OVER_GUARD, "reserved")
    run_until(sim, 100_001)
    assert _shadow(sim, 3) == (400_000, frozenset({0}), 400_000)


# A head held by a policy ``Defer`` (draining off, a cap that never binds). L (8 GPUs,
# 1,000 s) fills node 0; H (8 GPUs, 100 s) arrives at 20 s and fits node 1, and the policy
# holds it. A hold lasts until ``Resume`` or the event's end E = 500 s, so T = 500 s on
# N = {1}. S1 (2 GPUs, 50 s, at 30 s) ends by T and backfills on node 1; S2 (2 GPUs, 600 s,
# at 40 s) would hold node 1 past T and waits for H to end at 600 s.
HELD = inputs(
    (
        _job(1, 8, 1_000_000),
        _job(2, 8, 100_000, submit_ms=20_000),
        _job(3, 2, 50_000, submit_ms=30_000),
        _job(4, 2, 600_000, submit_ms=40_000),
    ),
    {"A": (0, 1)},
    events=(CurtailmentEvent(1, 5_000, 10_000, 500_000, 10**6),),
    power=POWER,
    horizon_ms=3_000_000,
)
HOLD = ((20_000, (Defer(2),)),)


def test_backfill_behind_a_head_held_by_the_policy() -> None:
    assert _starts(HELD, "blocked", Scripted(headroom=HOLD)) == {
        1: 0,
        2: 500_000,
        3: 600_000,
        4: 600_000,
    }
    assert _starts(HELD, "reserved", Scripted(headroom=HOLD)) == {
        1: 0,
        2: 500_000,
        3: 30_000,
        4: 600_000,
    }
    sim = _sim(HELD, "reserved", Scripted(headroom=HOLD))
    run_until(sim, 35_000)
    assert _shadow(sim, 2) == (500_000, frozenset({1}), 500_000)
    assert TransitionReason.HELD_BY_POLICY in {
        r.reason for r in records(sim).transitions if r.job_id == 2
    }


def test_an_early_release_returns_the_head_to_ordinary_backfill() -> None:
    # The policy releases H at 40 s. Under "blocked" node 1 is free and H starts at once.
    # Under "reserved" S1 holds two slots of node 1 until 80 s (it ended by T = 500 s), so
    # the released H is blocked for resources with the ordinary reservation: node 1 at 80 s.
    # S2 would outlast it and waits for H. The hold's reservation assumed the event's end,
    # so the early release costs H 40 s; it still starts long before T.
    policy = Scripted(headroom=(*HOLD, (40_000, (Resume(2),))))
    assert _starts(HELD, "blocked", policy) == {1: 0, 2: 40_000, 3: 140_000, 4: 140_000}
    assert _starts(HELD, "reserved", policy) == {1: 0, 2: 80_000, 3: 30_000, 4: 180_000}


# An overrun moves the shadow time (draining on). L (8 GPUs on node 0) is estimated at 250 s
# and runs 500 s. The cap (notice 10 s, active 20-300 s, 3,500 W) drains node 2 (3,280 W);
# node 1 stays ON and empty. H (16 GPUs, 100 s) arrives at 50 s: the wake of node 2 fails
# the cap, so H is cap-deferred. Before 250 s, L's estimated end is clamped to E = 300 s,
# so T = 300 s on N = {0, 1}. C (1 GPU, 150 s, at 200 s) would hold node 1 past it and is
# refused; D (1 GPU, 50 s, at 210 s) ends by it and starts (3,490 W). Once L outlives its
# estimate (250 s), the corrected estimate is 500 s, so the pass at D's end (260 s) finds
# T = 500 s, and C now ends by T: it starts. L ends at 500 s, as corrected, and H starts
# then on nodes 0 and 1, at T.
OVERRUN = inputs(
    (
        _job(1, 8, 500_000, estimate_ms=250_000),
        _job(2, 16, 100_000, submit_ms=50_000),
        _job(3, 1, 150_000, submit_ms=200_000),
        _job(4, 1, 50_000, submit_ms=210_000),
    ),
    {"A": (0, 1, 2)},
    events=(CurtailmentEvent(1, 10_000, 20_000, 300_000, 3_500),),
    horizon_ms=3_000_000,
)


def test_an_overrun_moves_the_shadow_time_of_a_deferred_head() -> None:
    assert _starts(OVERRUN, "blocked") == {1: 0, 2: 500_000, 3: 600_000, 4: 600_000}
    assert _starts(OVERRUN, "reserved") == {1: 0, 2: 500_000, 3: 260_000, 4: 210_000}
    sim = _sim(OVERRUN, "reserved")
    for time_ms, shadow in ((205_000, 300_000), (255_000, 500_000)):
        run_until(sim, time_ms)
        assert _shadow(sim, 2) == (shadow, frozenset({0, 1}), shadow)


def test_reserved_needs_easy_dispatch() -> None:
    with pytest.raises(ValidationError):
        EngineConfig(dispatch="fifo", deferred_backfill="reserved")
    assert EngineConfig(dispatch="easy", deferred_backfill="reserved").dispatch == "easy"
    with pytest.raises(InvalidInputError):
        create_sim(replace(WIDE, deferred_backfill="reserved"), Scripted())
    with pytest.raises(InvalidInputError):
        create_sim(replace(WIDE, dispatch="easy", deferred_backfill="other"), Scripted())  # type: ignore[arg-type]


def test_the_default_digest_is_unchanged_and_reserved_enters_it_only_with_events() -> None:
    def final(scenario: EngineInputs) -> bytes:
        sim = create_sim(scenario, Scripted())
        run_until(sim, scenario.horizon_ms)
        return digest(sim)

    easy = replace(OVER_GUARD, dispatch="easy")
    # The field is omitted from the encoding at its default, as when it did not exist.
    assert engine._encode(easy) == engine._encode(replace(easy, deferred_backfill="blocked"))
    assert b"deferred_backfill" not in engine._encode(easy)
    reserved = replace(easy, deferred_backfill="reserved")
    assert final(reserved) != final(easy)
    # Without events no head is ever deferred: the run is the same run, digest included.
    quiet = replace(easy, events=())
    assert final(replace(quiet, deferred_backfill="reserved")) == final(quiet)


EVENT = {"event_id": 1, "notice_ms": 0, "start_ms": 1, "end_ms": 2, "target_w": 0}
BASE = {
    "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]},
    "engine": {"dispatch": "easy"},
}


def _run_id(config: RunConfig) -> str:
    return make_run_identity(
        config, git_commit="a" * 40, lockfile=b"l", inputs_sha256="b" * 64, history_sha256="c" * 64
    ).run_id


def _config(deferred: str | None = None, *, events: bool = True) -> RunConfig:
    raw = json.loads(json.dumps(BASE))
    if deferred is not None:
        raw["engine"]["deferred_backfill"] = deferred
    if events:
        raw["events"] = [EVENT]
    return RunConfig.model_validate(raw)


def test_the_option_enters_the_run_identity_only_when_reserved_with_events() -> None:
    default = _config()
    assert b"deferred_backfill" not in canonical_config(default)
    assert canonical_config(_config("blocked")) == canonical_config(default)
    assert _run_id(_config("blocked")) == _run_id(default)
    assert b'"deferred_backfill":"reserved"' in canonical_config(_config("reserved"))
    assert _run_id(_config("reserved")) != _run_id(default)
    # A zero-event reference is the same run under either setting.
    assert _run_id(_config("reserved", events=False)) == _run_id(_config(events=False))
    # A sweep base has no events of its own; its setting still identifies the plan.
    sweeps = [
        SweepConfig.model_validate({"base": config.model_dump(mode="json"), "seeds": [0]})
        for config in (_config(events=False), _config("reserved", events=False))
    ]
    assert sweep_digest(sweeps[0]) != sweep_digest(sweeps[1])


def test_the_option_is_a_sweep_axis() -> None:
    sweep = SweepConfig.model_validate(
        {
            "base": {**BASE, "events": [EVENT]},
            "seeds": [0, 1],
            "grid": {"engine.deferred_backfill": ["blocked", "reserved"]},
        }
    )
    expanded = sweep.expand()
    assert [config.engine.deferred_backfill for config in expanded] == [
        "blocked",
        "reserved",
        "blocked",
        "reserved",
    ]
    assert len({_run_id(config) for config in expanded}) == 4
    jobs = (JobSpec(1, "A", "u", 0, 10, 10, 1, 1, None, 0, 0, 800, 0, 10),)
    assert build_engine_inputs(expanded[1], jobs, ()).deferred_backfill == "reserved"
    with pytest.raises(ValidationError):
        SweepConfig.model_validate(
            {
                "base": {"topology": BASE["topology"]},
                "seeds": [0],
                "grid": {"engine.deferred_backfill": ["reserved"]},
            }
        )


def _stored(name: str, configuration: dict, events: bool) -> StoredRun:
    configuration = json.loads(json.dumps(configuration))
    configuration["events"] = [EVENT] if events else []
    identity = {"run_id": name * 64, "inputs_sha256": "b" * 64, "history_sha256": "c" * 64}
    return StoredRun(
        Path(name),
        {"configuration": configuration, "identity": identity},
        SimRecords((), (), ()),
        (),
    )


def test_a_reserved_run_pairs_with_a_zero_event_reference_of_either_setting() -> None:
    run = _stored("a", _config("reserved").model_dump(mode="json"), events=True)
    old = _config(events=False).model_dump(mode="json")
    del old["engine"]["deferred_backfill"]  # an export written before the option existed
    for reference in (
        _stored("b", _config(events=False).model_dump(mode="json"), events=False),
        _stored("c", old, events=False),
    ):
        assert find_reference(run, [reference]).path == reference.path
    fifo = _config(events=False).model_dump(mode="json")
    fifo["engine"]["dispatch"] = "fifo"
    with pytest.raises(ValueError, match="no zero-event reference"):
        find_reference(run, [_stored("d", fifo, events=False)])


def test_queue_aware_pricing_looks_behind_a_deferred_head_only_when_reserved() -> None:
    # The scenario of the backfill preview test: H (8 GPUs) has no gang even with S paused,
    # and C (1 GPU) would backfill but fails the announced cap. Shown as DEFERRED, H stops the
    # search under "blocked"; under "reserved" the engine would reconsider such a cap-deferred
    # head and backfill behind it with the ordinary reservation, so C is priced.
    scenario = inputs(
        (
            _job(1, 6, 100_000),
            _job(2, 8, 200_000),
            _job(3, 1, 300_000),
            _job(4, 8, 50_000, submit_ms=1_000),
            _job(5, 1, 10_000, submit_ms=3_000),
        ),
        {"A": (0, 1)},
        events=(CurtailmentEvent(1, 2_000, 60_000, 90_000, 4_700),),
        power=POWER,
    )
    sim = _sim(scenario, "blocked")
    run_until(sim, 3_001)
    view = engine._view(sim)
    jobs = tuple(
        replace(entry, state=JobState.DEFERRED) if entry.job_id == 4 else entry
        for entry in view.jobs
    )
    small = next(entry for entry in view.jobs if entry.job_id == 3)
    for mode, expected in (("blocked", None), ("reserved", 5)):
        shown = replace(view, jobs=jobs, deferred_backfill=mode)
        blocked = _blocked_head(small, shown, 60_000)
        assert (None if blocked is None else blocked.job_id) == expected
