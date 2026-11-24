"""Toy 4: drain at cap start, a wake that fails the guard, a wake at cap end, waking power
and wake completion. The hand-derived timeline is in internal/toy-instances.md (Toy 4).

Tenant A owns nodes 0 and 1. J1 (8 GPUs, 100 min) and J2 (8 GPUs, 10 min) start at 0 on
nodes 0 and 1; J3 (8 GPUs, 20 min) queues behind them. The event is announced at 5 min,
active 10-20 min, target 2,480 W, and the test policy takes no action. J2 completes at the
cap start, the empty node 1 drains, J3's wake would exceed the active cap and J3 is
cap-deferred; at cap end it wakes node 1 (800 W for 5 min) and starts on it at 25 min.
"""

from fairdr.core.engine import _power, create_sim, observe_jobs, records, run_until
from fairdr.core.invariants import check
from fairdr.metrics.core import energy_mj
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState, TransitionReason
from tests.fixtures.engine_cases import MINUTE, Scripted, inputs, job

R = TransitionReason
S = JobState
TOY4 = inputs(
    (
        job(1, "A", service_ms=100 * MINUTE, gpus=8),
        job(2, "A", service_ms=10 * MINUTE, gpus=8),
        job(3, "A", service_ms=20 * MINUTE, gpus=8),
    ),
    {"A": (0, 1)},
    events=(CurtailmentEvent(1, 5 * MINUTE, 10 * MINUTE, 20 * MINUTE, 2_480),),
    horizon_ms=200 * MINUTE,
)

# (minute, reason, job, node, state before, state after, watts before, watts after, cap)
TIMELINE = [
    (0, R.ARRIVED, 1, None, S.NOT_ARRIVED, S.QUEUED, 1_600, 1_600, None),
    (0, R.ARRIVED, 2, None, S.NOT_ARRIVED, S.QUEUED, 1_600, 1_600, None),
    (0, R.ARRIVED, 3, None, S.NOT_ARRIVED, S.QUEUED, 1_600, 1_600, None),
    (0, R.ADMITTED, 1, None, S.QUEUED, S.RUNNING, 1_600, 3_280, None),
    (0, R.ADMITTED, 2, None, S.QUEUED, S.RUNNING, 3_280, 4_960, None),
    (0, R.NO_RESOURCES, 3, None, None, None, 4_960, 4_960, None),
    (5, R.EVENT_ANNOUNCED, None, None, None, None, 4_960, 4_960, None),
    (5, R.NO_RESOURCES, 3, None, None, None, 4_960, 4_960, None),
    (10, R.COMPLETED, 2, None, S.RUNNING, S.DONE, 4_960, 3_280, None),
    (10, R.CAP_STARTED, None, None, None, None, 3_280, 3_280, 2_480),
    (10, R.NODE_DRAINED, None, 1, None, None, 3_280, 2_480, 2_480),
    (10, R.CAP_DEFERRED, 3, None, S.QUEUED, S.DEFERRED, 2_480, 2_480, 2_480),
    (20, R.CAP_ENDED, None, None, None, None, 2_480, 2_480, None),
    (20, R.DEFERRAL_CLEARED_AT_CAP_END, 3, None, S.DEFERRED, S.QUEUED, 2_480, 2_480, None),
    (20, R.WAKE_STARTED, None, 1, None, None, 2_480, 3_280, None),
    (25, R.WAKE_COMPLETED, None, 1, None, None, 3_280, 3_280, None),
    (25, R.ADMITTED, 3, None, S.QUEUED, S.RUNNING, 3_280, 4_960, None),
    (45, R.COMPLETED, 3, None, S.RUNNING, S.DONE, 4_960, 3_280, None),
    (100, R.COMPLETED, 1, None, S.RUNNING, S.DONE, 3_280, 1_600, None),
]

# Facility (actual, reserved) draw just after the last record of each listed minute.
DRAW = {0: (4_960, 4_960), 10: (2_480, 2_480), 20: (3_280, 4_960), 25: (4_960, 4_960)}


def test_toy4_reproduces_the_hand_derived_timeline() -> None:
    sim = create_sim(TOY4, Scripted())
    for minute, draw in DRAW.items():
        run_until(sim, minute * MINUTE + 1)
        assert (_power(sim), _power(sim, True)) == draw
    run_until(sim, 120 * MINUTE)
    check(sim)
    log = records(sim)
    assert [
        (
            record.time_ms // MINUTE,
            record.reason,
            record.job_id,
            record.node_id,
            record.state_before,
            record.state_after,
            record.power_before_w,
            record.power_after_w,
            record.cap_w,
        )
        for record in log.transitions
    ] == TIMELINE
    assert all(record.time_ms % MINUTE == 0 for record in log.transitions)
    assert [
        (c.job_id, c.kind, c.cause_event_id, c.interval_start_ms, c.interval_end_ms, c.gpu_ms)
        for c in log.charges
    ] == [(3, "defer", 1, 10 * MINUTE, 20 * MINUTE, 8 * 10 * MINUTE)]
    assert log.violations == ()
    assert [(o.job_id, o.first_start_ms, o.finish_ms) for o in observe_jobs(sim)] == [
        (1, 0, 100 * MINUTE),
        (2, 0, 10 * MINUTE),
        (3, 25 * MINUTE, 45 * MINUTE),
    ]
    # 4,960 W x 10 + 2,480 W x 10 + 3,280 W x 5 + 4,960 W x 20 = 190,000 W-min to 45 min,
    # then 3,280 W x 55 min and 1,600 W x 20 min.
    assert sim.energy_mj == (190_000 + 3_280 * 55 + 1_600 * 20) * MINUTE
    assert energy_mj(log, sim.now_ms) == sim.energy_mj
