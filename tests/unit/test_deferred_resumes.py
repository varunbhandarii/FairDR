"""A deferred head's reservation counts its tenant's paused jobs, which resume at the event's
end ahead of it (``deferred_backfill: "reserved"``), solved by hand.

Defaults as in ``test_deferred_backfill``: 8-GPU nodes, host 560 W, bare idle 30 W, active
240 W per GPU (an occupied slot adds 210 W, an empty node draws 800 W), draining off,
checkpoint stalls of 0 (a pause keeps its progress), and every scheduler estimate equal to
the service.
"""

from dataclasses import replace

from fairdr.core import engine
from fairdr.core.engine import EngineInputs, create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import JobState, TransitionReason
from fairdr.policies.api import Pause
from fairdr.policies.backfill import DeferredReservation, deferred_reservation, deferred_start
from tests.fixtures.engine_cases import DEFAULT_POWER, Scripted, inputs, job

POWER = replace(DEFAULT_POWER, drain_empty_nodes=False)


def _job(
    job_id: int, gpus: int, service_ms: int, submit_ms: int = 0, restore_ms: int = 0
) -> JobSpec:
    spec = job(
        job_id, "A", submit_ms=submit_ms, service_ms=service_ms, gpus=gpus, restore_ms=restore_ms
    )
    return replace(spec, scheduler_estimate_ms=service_ms)


def _run(
    scenario: EngineInputs, policy: Scripted, probe_ms: int, head: int
) -> tuple[dict[int, int | None], DeferredReservation, dict[int, frozenset[int]]]:
    """Starts, the head's reservation at ``probe_ms`` (engine and view agree), and the
    resumed jobs' gangs."""
    sim = create_sim(replace(scenario, dispatch="easy", deferred_backfill="reserved"), policy)
    run_until(sim, probe_ms)
    index = sim._job_index[head]
    assert engine._state(sim, index) is JobState.DEFERRED
    reservation = engine._deferred_reservation(sim, index)
    assert reservation is not None
    assert deferred_reservation(engine._view(sim), head) == reservation
    run_until(sim, scenario.horizon_ms)
    check(sim)
    assert records(sim).violations == ()
    starts: dict[int, int | None] = {}
    for obs in observe_jobs(sim):
        starts[obs.job_id] = obs.first_start_ms
    resumed: dict[int, frozenset[int]] = {}
    for record in records(sim).transitions:
        if record.reason is TransitionReason.RESUMED and record.job_id is not None:
            resumed[record.job_id] = frozenset(node for node, _ in record.allocation_after or ())
    return starts, reservation, resumed


# A resume pushed onto the head's node by a backfilled job.
#
# Node 0 holds Z (4 GPUs, 5,000 s) and P (4 GPUs, 1,000 s, restore 20 s); node 1 is empty.
# The policy pauses P at the cap's start (50 s; active until E = 300 s, 3,500 W). H (8 GPUs)
# arrives at 100 s and fits node 1, but 2,440 + 1,680 W fails the cap: H is cap-deferred.
# At E, P resumes first, onto its best fit, node 0 (4 free slots), and H takes node 1. So
# the reservation is T = E on N = {1}, with node 0 claimed by P from E.
#
# C (4 GPUs, 2,000 s) arrives at 110 s; its best fit is node 0, off N. Without the claim,
# as when the reservation ignored resumes, C started at once (3,280 W): at E node 0 was
# full, P resumed onto node 1, and H waited for P until 1,270 s. With the claim, C must end
# by E on node 0: it is refused, P resumes on node 0 at E, H starts at E, and C follows on
# node 1 when H ends at 360 s.
REDIRECT = inputs(
    (
        _job(1, 4, 5_000_000),
        _job(2, 4, 1_000_000, restore_ms=20_000),
        _job(3, 8, 60_000, submit_ms=100_000),
        _job(4, 4, 2_000_000, submit_ms=110_000),
    ),
    {"A": (0, 1)},
    events=(CurtailmentEvent(1, 40_000, 50_000, 300_000, 3_500),),
    power=POWER,
    horizon_ms=10_000_000,
)


def test_a_resume_no_longer_blocks_the_deferred_head() -> None:
    starts, reservation, resumed = _run(REDIRECT, Scripted(signal=((1, (Pause(2),)),)), 120_000, 3)
    assert reservation == DeferredReservation(300_000, frozenset({1}), 300_000, ((0, 300_000),))
    assert reservation.limits() == {0: 300_000, 1: 300_000}
    assert starts == {1: 0, 2: 0, 3: 300_000, 4: 360_000}
    assert resumed[2] == {0}


# The shadow time counts the resume ahead of the head.
#
# P (8 GPUs, 1,000 s, restore 20 s) runs on node 0, a filler on node 1 until 30 s, and K
# (8 GPUs, 5,000 s) on node 2. The policy pauses P at 50 s (cap active until E = 300 s,
# 6,000 W). H (16 GPUs) arrives at 100 s and fits nodes 0 and 1, but 4,080 + 3,360 W fails
# the cap. At E, P resumes onto node 0 (the lowest wholly free node) and holds it for 20 s
# of restore plus 950 s of remaining work, until 1,270 s; H needs a second whole node, so
# T = 1,270 s on N = {0, 1}, and node 0 is claimed from E. H starts exactly then. Ignoring
# the resume, the reservation said T = E, and the head started 970 s after it.
WHOLE = inputs(
    (
        _job(1, 8, 1_000_000, restore_ms=20_000),
        _job(2, 8, 30_000),
        _job(3, 8, 5_000_000),
        _job(4, 16, 60_000, submit_ms=100_000),
        _job(5, 4, 600_000, submit_ms=110_000),
    ),
    {"A": (0, 1, 2)},
    events=(CurtailmentEvent(1, 40_000, 50_000, 300_000, 6_000),),
    power=POWER,
    horizon_ms=10_000_000,
)


def test_the_shadow_time_counts_the_resume_ahead_of_the_head() -> None:
    starts, reservation, resumed = _run(WHOLE, Scripted(signal=((1, (Pause(1),)),)), 120_000, 4)
    assert reservation == DeferredReservation(
        1_270_000, frozenset({0, 1}), 1_270_000, ((0, 300_000),)
    )
    assert starts[4] == reservation.start_ms
    assert resumed[1] == {0}
    # C (4 GPUs, 600 s) would end at 710 s on node 0, claimed from E: it waits for E and
    # then backfills behind the released head on node 1.
    assert starts[5] == 300_000


def test_paused_jobs_resume_in_order_on_their_best_fit_or_by_waking_nodes() -> None:
    # Node 0 is free; nodes 1 and 2 are OFF; E = 1,000 ms, wake 300 ms. A paused 8-GPU job
    # takes node 0 at E for 100 ms, so the 16-GPU head waits for the OFF nodes at 1,300 ms
    # and, waking node 1, its bound is 1,000 ms.
    assert deferred_start({0: 8}, {}, [1, 2], [], [(8, 100)], 1_000, 300, 16, 8) == (
        DeferredReservation(1_300, frozenset({0, 1}), 1_000, ((0, 1_000),))
    )
    # A paused 8-GPU job that does not fit node 0 (4 free) wakes node 1 instead, so a
    # 4-GPU head still fits node 0 at E, and no ON node is claimed.
    assert deferred_start({0: 4}, {}, [1], [], [(8, 100)], 1_000, 300, 4, 8) == (
        DeferredReservation(1_000, frozenset({0}), 1_000, ())
    )
    # A paused job that fits nowhere waits; one later in order that fits resumes first.
    assert deferred_start({0: 2}, {}, [], [(1_500, 0, 6)], [(8, 50), (2, 400)], 1_000, 0, 8, 8) == (
        DeferredReservation(1_550, frozenset({0}), 1_550, ((0, 1_000),))
    )
    # The head's own reserved slots count for it, never for a paused job.
    assert deferred_start({0: 0}, {0: 4}, [], [], [(4, 50)], 1_000, 0, 4, 8) == (
        DeferredReservation(1_000, frozenset({0}), 1_000, ())
    )
