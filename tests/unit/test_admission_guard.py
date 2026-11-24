"""The admission guard prices the admitted job before the drain rule, never credits a
drain of a node the job occupies, and gives no drain credit while a cap is active."""

from fairdr.core.engine import (
    _fits_power,
    _placement,
    _projected_admission,
    _view,
    create_sim,
    observe_jobs,
    records,
    run_until,
)
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import TransitionReason
from fairdr.policies.api import Pause, Resume
from fairdr.policies.common import projected_admission_w
from tests.fixtures.engine_cases import Scripted, inputs, job


def _reasons(sim, *wanted: TransitionReason) -> list[tuple[int, TransitionReason, int | None]]:
    return [
        (record.time_ms, record.reason, record.job_id if record.node_id is None else record.node_id)
        for record in records(sim).transitions
        if record.reason in wanted
    ]


def test_notice_admission_cannot_credit_the_drain_of_its_own_node() -> None:
    # A's job runs on node 0; B's arrives during notice and would occupy empty node 1,
    # which the cap start can drain only if B is withheld.
    sim = create_sim(
        inputs(
            (job(1, "A"), job(2, "B", submit_ms=2_000)),
            {"A": (0,), "B": (1,)},
            events=(CurtailmentEvent(1, 1_000, 5_000, 10_000, 1_300),),
        ),
        Scripted(),
    )
    run_until(sim, 2_000)
    run_until(sim, 2_001)
    view = _view(sim)
    placement = ((1, 0),)
    assert _placement(sim, 1) == placement
    # 1,810 W reserved + 210 W for B; node 1 is B's own and node 0 is occupied: no drain.
    assert projected_admission_w(view, 2, placement, deadline_ms=5_000) == 2_020
    assert _projected_admission(sim, 1, placement, 5_000) == 2_020
    assert not _fits_power(sim, 1, placement)
    run_until(sim, 11_000)
    check(sim)
    assert observe_jobs(sim)[1].first_start_ms is None
    assert _reasons(sim, TransitionReason.CAP_DEFERRED, TransitionReason.NODE_DRAINED)[:2] == [
        (2_000, TransitionReason.CAP_DEFERRED, 2),
        (5_000, TransitionReason.NODE_DRAINED, 1),
    ]
    assert records(sim).violations == ()


def test_notice_admission_still_credits_drains_of_other_empty_nodes() -> None:
    # C's node 2 is empty and will drain at cap start, which makes room for B on node 1.
    sim = create_sim(
        inputs(
            (job(1, "A"), job(2, "B", submit_ms=2_000)),
            {"A": (0,), "B": (1,), "C": (2,)},
            events=(CurtailmentEvent(1, 1_000, 5_000, 10_000, 2_100),),
        ),
        Scripted(),
    )
    run_until(sim, 2_001)
    check(sim)
    # 2,610 W reserved + 210 W = 2,820 W; draining node 2 at cap start leaves 2,020 W.
    assert observe_jobs(sim)[1].first_start_ms == 2_000
    assert _reasons(sim, TransitionReason.NODE_DRAINED) == []
    run_until(sim, 10_001)
    assert _reasons(sim, TransitionReason.NODE_DRAINED) == [
        (5_000, TransitionReason.NODE_DRAINED, 2)
    ]
    assert records(sim).violations == ()


def test_active_cap_wake_gets_no_drain_credit() -> None:
    # K is paused at cap start and its node drained; M finishes on C's node during the cap,
    # leaving node 3 empty but ON. K's resume would need node 2 woken: 2,400 W + 2,480 W
    # exceeds 4,100 W, and node 3 is not drained by any release, so the wake must wait.
    sim = create_sim(
        inputs(
            (job(1, "B", service_ms=1_000_000, gpus=8), job(2, "C", service_ms=3_000, gpus=8)),
            {"A": (0, 1), "B": (2,), "C": (3,)},
            events=(CurtailmentEvent(1, 1_000, 2_000, 900_000, 4_100),),
        ),
        Scripted(signal=((1, (Pause(1),)),), headroom=((3_000, (Resume(1),)),)),
    )
    run_until(sim, 900_001)
    check(sim)
    assert records(sim).violations == ()
    assert (3_000, TransitionReason.OVER_POWER, 1) in _reasons(sim, TransitionReason.OVER_POWER)
    assert all(time >= 900_000 for time, _, _ in _reasons(sim, TransitionReason.WAKE_STARTED))
