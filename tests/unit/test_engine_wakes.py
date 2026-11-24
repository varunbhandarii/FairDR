"""Node wakes: cap-start order, reservations after admission, record power and deferrals."""

from fairdr.core.engine import create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import TransitionReason
from tests.fixtures.engine_cases import Scripted, inputs, job

NODE_REASONS = {
    TransitionReason.NODE_DRAINED,
    TransitionReason.WAKE_STARTED,
    TransitionReason.WAKE_COMPLETED,
    TransitionReason.WAKE_CANCELLED,
}


def _node_records(sim) -> list[tuple[int, TransitionReason, int | None]]:
    return [
        (record.time_ms, record.reason, record.node_id)
        for record in records(sim).transitions
        if record.reason in NODE_REASONS
    ]


def test_cap_start_drains_before_it_cancels_a_wake_admitted_at_notice() -> None:
    # Event 1 drains B's node 2. During event 2's notice B's job wakes it: 1,600 W + 2,480 W
    # promised exceeds 3,300 W, but draining A's empty node 1 at cap start leaves 3,280 W.
    # Cap start must make that drain rather than cancel the wake it was admitted against.
    sim = create_sim(
        inputs(
            (job(1, "B", submit_ms=4_000, service_ms=1_000_000, gpus=8),),
            {"A": (0, 1), "B": (2,)},
            events=(
                CurtailmentEvent(1, 0, 1_000, 2_000, 1_600),
                CurtailmentEvent(2, 3_000, 10_000, 1_000_000, 3_300),
            ),
        ),
        Scripted(),
    )
    run_until(sim, 1_000_001)
    check(sim)
    assert _node_records(sim) == [
        (1_000, TransitionReason.NODE_DRAINED, 2),
        (4_000, TransitionReason.WAKE_STARTED, 2),
        (10_000, TransitionReason.NODE_DRAINED, 1),
        (304_000, TransitionReason.WAKE_COMPLETED, 2),
    ]
    assert observe_jobs(sim)[0].first_start_ms == 304_000
    assert records(sim).violations == ()
