from dataclasses import replace

from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import NodeState, PausePlanView
from fairdr.policies.api import ClusterView
from fairdr.policies.common import marginal_relief_w, projected_reserved_w
from tests.fixtures.views import JobDraft, cluster_view, tenants


def case(target: int = 0) -> ClusterView:
    return replace(
        cluster_view(
            tenants(("A", 1)),
            (JobDraft(1, "A", gpus=4), JobDraft(2, "A", gpus=4)),
            event=CurtailmentEvent(1, 0, 1000, 10000, target),
        ),
        drain_empty_nodes=True,
    )


def test_last_release_credits_host_once_and_pruning_cannot_keep_a_phantom_drain() -> None:
    value = case()
    assert projected_reserved_w(value, (), deadline_ms=1000) == 2480
    assert projected_reserved_w(value, (1,), deadline_ms=1000) == 1640
    assert marginal_relief_w(value, (1,), 2, deadline_ms=1000) == 1640
    assert projected_reserved_w(value, (1, 2), deadline_ms=1000) == 0
    assert projected_reserved_w(value, (2,), deadline_ms=1000) == 1640


def test_target_stops_draining_and_can_couple_other_tenants() -> None:
    value = replace(
        cluster_view(
            tenants(("A", 1), ("B", 1)),
            (JobDraft(1, "A", gpus=8),),
            event=CurtailmentEvent(1, 0, 1000, 10000, 2000),
        ),
        drain_empty_nodes=True,
    )
    # 3280 W -> drain B -> 2480 W; releasing A reaches 1600 W with no drain.
    assert projected_reserved_w(value, (), deadline_ms=1000) == 2480
    assert projected_reserved_w(value, (1,), deadline_ms=1000) == 1600
    assert marginal_relief_w(value, (), 1, deadline_ms=1000) == 880


def test_idle_node_drain_order_is_descending_and_never_runs_without_target() -> None:
    value = replace(
        cluster_view(tenants(("A", 3)), (), event=CurtailmentEvent(1, 0, 1000, 10000, 1700)),
        drain_empty_nodes=True,
    )
    nodes = tuple(
        replace(
            node,
            host_w=560 + node.node_id * 100,
            reserved_power_w=800 + node.node_id * 100,
            actual_power_w=800 + node.node_id * 100,
        )
        for node in value.nodes
    )
    value = replace(value, nodes=nodes, reserved_power_w=2700, power_w=2700)
    assert projected_reserved_w(value, (), deadline_ms=1000) == 1700
    outside = replace(value, active_event=None, cap_w=None, announced_target_w=None)
    assert projected_reserved_w(outside, (), deadline_ms=1000) == 2700


def test_off_waking_and_reserved_nodes_never_receive_an_empty_node_credit() -> None:
    value = replace(
        cluster_view(tenants(("A", 3)), (), event=CurtailmentEvent(1, 0, 1000, 10000, 0)),
        drain_empty_nodes=True,
    )
    off = replace(value.nodes[0], state=NodeState.OFF, reserved_power_w=0, actual_power_w=0)
    waking = replace(value.nodes[1], state=NodeState.WAKING, wake_reserved_for=9)
    reserved = replace(value.nodes[2], slot_reserved_for=(9,) + (None,) * 7)
    value = replace(value, nodes=(off, waking, reserved), reserved_power_w=1600, power_w=1600)
    assert projected_reserved_w(value, (), deadline_ms=1000) == 1600


def test_excluded_plan_is_restored_before_drain_decisions() -> None:
    value = replace(
        case(), pause_plans=(PausePlanView(1, 1, 1000, 900), PausePlanView(2, 1, 1000, 900))
    )
    assert projected_reserved_w(value, (), deadline_ms=1000) == 0
    assert projected_reserved_w(value, (), deadline_ms=1000, exclude_plan_job_ids=(2,)) == 1640
