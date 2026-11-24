from dataclasses import replace
from decimal import Decimal

import pytest

from fairdr.config import FairDRConfig
from fairdr.core import engine
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState, NodeState
from fairdr.policies.common import _blocked_head, _estimated_cost
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.workload.attributes import predicted_service_ms
from tests.fixtures.toys import toy1
from tests.fixtures.views import JobDraft, cluster_view, tenants


@pytest.mark.parametrize(
    "restore,expected,expected_fallback",
    [
        (900, (10000, 1000, 0), (10000, 1000, 0)),
        (901, (9921, 921, 0), (10000, 1000, 0)),
        (1100, (10100, 1100, 0), (10100, 1100, 0)),
    ],
)
def test_restoring_candidate_uses_observable_restore_end_and_prediction_limit(
    restore: int,
    expected: tuple[int, int, int],
    expected_fallback: tuple[int, int, int],
) -> None:
    view = cluster_view(
        tenants(("A", 1)),
        (
            JobDraft(
                1,
                "A",
                state=JobState.RESTORING,
                restore_ms=restore,
                ckpt_stall_ms=100,
                predicted_service_ms=20,
            ),
        ),
        event=CurtailmentEvent(1, 0, 1000, 10000, 800),
    )
    assert _estimated_cost(view.jobs[0], view, 1000, fallback=False) == expected
    assert _estimated_cost(view.jobs[0], view, 1000, fallback=True) == expected_fallback


@pytest.mark.parametrize(
    "level,triggers", [("0", False), (".10", False), (".25", False), (".50", True), ("1.00", True)]
)
def test_real_completion_feedback_at_every_prediction_error_level(
    level: str, triggers: bool
) -> None:
    base = toy1(events=False)
    jobs = tuple(
        replace(
            base.jobs[0],
            job_id=i,
            gpus=1,
            service_ms=10000,
            predicted_service_ms=predicted_service_ms(i, 10000, 0, Decimal(level)),
        )
        for i in range(32)
    )
    event = CurtailmentEvent(1, 50000, 60000, 80000, 480)
    inputs = replace(base, jobs=jobs, events=(event,), horizon_ms=100000)
    sim = engine.create_sim(inputs, FairDR(FairDRConfig()))
    engine.run_until(sim, 50001)
    state = sim.policy_state
    assert isinstance(state, FairDRState)
    assert len(state.completions) == 32
    assert state.prediction_fallback is triggers


@pytest.mark.parametrize("target,blocked", [(7959, True), (7960, False)])
def test_multinode_head_prices_wake_maximum_and_host_power(target: int, blocked: bool) -> None:
    view = cluster_view(
        tenants(("A", 2), ("B", 1)),
        (
            JobDraft(1, "A", gpus=8),
            JobDraft(2, "B", gpus=8),
            JobDraft(3, "A", gpus=14, state=JobState.QUEUED),
        ),
        event=CurtailmentEvent(1, 0, 1000, 10000, target),
    )
    off = replace(
        view.nodes[1], state=NodeState.OFF, actual_power_w=0, reserved_power_w=0, waking_node_w=3000
    )
    view = replace(
        view,
        nodes=(view.nodes[0], off, view.nodes[2]),
        reserved_power_w=4960,
        power_w=4960,
        drain_empty_nodes=True,
    )
    # Release 1680 W; head uses 8 ON slots (+1680 W) and wakes one OFF node (+3000 W).
    assert (_blocked_head(view.jobs[0], view, 1000) is not None) is blocked


def test_multinode_head_cannot_pack_across_only_partial_nodes() -> None:
    view = cluster_view(
        tenants(("A", 3)),
        (
            JobDraft(1, "A", gpus=4),
            JobDraft(2, "A", gpus=4),
            JobDraft(3, "A", gpus=2, allocation=((1, 0), (1, 1))),
            JobDraft(4, "A", gpus=4, allocation=((2, 0), (2, 1), (2, 2), (2, 3))),
            JobDraft(5, "A", gpus=14, state=JobState.QUEUED),
        ),
        event=CurtailmentEvent(1, 0, 1000, 10000, 0),
    )
    # There are 14 free slots after pausing 1, but none of the nodes is empty.
    assert _blocked_head(view.jobs[0], view, 1000) is None
