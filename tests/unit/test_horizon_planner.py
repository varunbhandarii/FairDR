"""The horizon planner: what a forecast buys, what prediction error costs, and identities.

The micro-scenarios are derived by hand (see the planner design note): each pause frees
1,680 W, checkpoints and restores are free, so a pause's harm is its hold over the
predicted service. The forecast arm knows each later event's reference draw P_ref, the
zero-event draw at its start, so a later event's baseline need is max(0, P_ref - target);
a spill adds the spilled job's unrefilled freeable watts, priced at the cheapest known
relief per watt there (a live job still running, or re-pausing the spilled job).
"""

from dataclasses import replace
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.api import ClusterView
from fairdr.policies.baselines import (
    DAY_MS,
    EventLoad,
    GreedyState,
    HorizonPlanner,
    TenantQuota,
    ThroughputGreedy,
)
from fairdr.policies.common import greedy_score
from tests.fixtures.micro import pl, pl_anchor, run, victims
from tests.fixtures.toys import toy1, toy2
from tests.fixtures.views import JobDraft, cluster_view, cluster_views, tenants
from tests.policy_cases import MINUTE

CONFIG = FairDRConfig(eta=Decimal(0))
TWO = tenants(("A", 1), ("B", 1))


def forecast(inputs: EngineInputs, *draws: int, horizon_ms: int | None = None) -> HorizonPlanner:
    """The forecast arm with the calendar and each event's reference draw, in event order."""
    loads = tuple(EventLoad(e.event_id, w) for e, w in zip(inputs.events, draws, strict=True))
    return HorizonPlanner(CONFIG, True, inputs.events, horizon_ms=horizon_ms, loads=loads)


def test_names_state_and_validation() -> None:
    assert HorizonPlanner(CONFIG, True).name == "horizon-planner"
    assert HorizonPlanner(CONFIG, False).name == "horizon-planner-no-forecast"
    assert HorizonPlanner(CONFIG, True).init_state(TWO) == GreedyState(
        (TenantQuota("A", 8), TenantQuota("B", 8)), None, (), False
    )
    event = CurtailmentEvent(1, 0, 10, 20, 0)
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, False, (event,))
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, False, loads=(EventLoad(1, 5),))
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, True, (event, event))
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, True, horizon_ms=0)
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, True, (event,), loads=(EventLoad(2, 5),))
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, True, (event,), loads=(EventLoad(1, 5), EventLoad(1, 6)))
    with pytest.raises(ValueError):
        HorizonPlanner(CONFIG, True, (event,), loads=(EventLoad(1, -1),))


def test_pl1_a_forecast_avoids_pushing_a_nearly_done_job_into_the_next_event() -> None:
    # Zero-event draws: 3,840 W at E1's start (both run), 2,160 W at E2's (J2 done by 3,000).
    # At E1's notice (2,940): J1 has 560 min left (finish 3,500), J2 60 (finish 3,000).
    # Myopic ranks: J2 1,680 / (60/3,000) = 84,000 beats J1 1,680 / (60/2,500) = 70,000,
    # so J2 is paused, finishes at 3,060 instead of 3,000, and E2 (from 3,040) needs a gang:
    # J2 again. The forecast arm: E2's baseline need is max(0, 2,160 - 2,160) = 0; pausing
    # J2 spills it past 3,040 and nothing waits in B, so it adds 1,680 W of need, priced at
    # the cheaper of J1 (0.024 / 1,680) and re-pausing J2 (0.02 / 1,680): J2 costs
    # 0.02 + 0.02 = 0.04, J1 0.024 with no spill, so J1 is paused and E2 needs nothing.
    inputs = pl()
    assert victims(run(inputs, forecast(inputs, 3_840, 2_160))) == [[1], []]
    assert victims(run(inputs, HorizonPlanner(CONFIG, False))) == [[2], [2]]
    assert victims(run(inputs, ThroughputGreedy(CONFIG))) == [[2], [2]]


def test_pl2_a_misprediction_hides_the_spill_and_the_advantage_disappears() -> None:
    # J2 is predicted at 3,200 min (true 3,000), so the planner expects it to run through
    # E2 whatever it does: no spill, no induced cost, and it pauses J2 (60/3,200 < 60/2,500)
    # like the myopic arm. J2 really finishes at 3,060 and E2 pauses it again. The expected
    # values are unchanged by the load forecast: the reference draws are the true ones
    # (3,840 and 2,160 W), but whether a pause spills is judged on predicted finishes, and
    # the reference draw only sets the baseline need, which a non-spill never adds to.
    inputs = pl(j2_predicted_min=3_200)
    assert victims(run(inputs, forecast(inputs, 3_840, 2_160))) == [[2], [2]]
    assert victims(run(inputs, HorizonPlanner(CONFIG, False))) == [[2], [2]]


def test_anchor_geometry_the_forecast_sees_the_next_days_event() -> None:
    # Events at 15:00 on consecutive days (900-1,080 and 2,340-2,520), notices at 14:30;
    # zero-event draws 3,840 W at E1's start and 2,160 W at E2's (J2 done by 2,220).
    # At E1's notice (870) J2 has 1,350 min left (finish 2,220) and J1 1,730 (finish 2,600).
    # Myopic: J2 (180/2,220 = 0.0811) beats J1 (180/2,000 = 0.09), so J2 is paused, slips
    # to 2,400, past E2's start, and E2 pauses it again. The forecast arm: E2's baseline
    # need is 0; pausing J2 adds 1,680 W there (nothing waits in B), priced at re-pausing
    # J2 (0.0811 / 1,680, cheaper than J1's 0.09), so J2 costs 0.162 and J1 (0.09, no
    # spill) is paused; J2 finishes at 2,220 and E2 needs nothing. A 24-hour window from
    # the notice ends at 2,310, 30 minutes before E2 starts, and plans myopically.
    inputs = pl_anchor()
    assert victims(run(inputs, forecast(inputs, 3_840, 2_160))) == [[1], []]
    assert victims(run(inputs, HorizonPlanner(CONFIG, False))) == [[2], [2]]
    assert victims(run(inputs, ThroughputGreedy(CONFIG))) == [[2], [2]]
    day = forecast(inputs, 3_840, 2_160, horizon_ms=DAY_MS)
    assert victims(run(inputs, day)) == [[2], [2]]


def test_queued_work_refilling_the_spilled_slots_makes_the_forecast_myopic() -> None:
    # As the anchor scenario, but B's J3 (8 GPUs) waits behind J2. In the zero-event run J3
    # takes B's node at 2,220 and runs through E2, so E2's reference draw is 3,840 W and its
    # baseline need is 1,680 W. Pausing J2 at E1 still spills it past E2's start, but J3
    # would have filled all 8 of its GPUs anyway (first fit: 8 free GPUs take J3, none do
    # once J2 holds them), so the spill adds no draw and no induced cost: the forecast arm
    # pauses J2 like the myopic arm, and E2 pauses J2 again. Without the refill check the
    # 1,680 W spill would be priced at 0.0811 and J1 would be paused instead.
    inputs = pl_anchor(refill=True)
    assert victims(run(inputs, forecast(inputs, 3_840, 3_840))) == [[2], [2]]
    assert victims(run(inputs, HorizonPlanner(CONFIG, False))) == [[2], [2]]
    unrefilled = pl_anchor()
    assert victims(run(unrefilled, forecast(unrefilled, 3_840, 3_840))) == [[1], []]


def test_without_loads_the_forecast_arm_projects_the_live_jobs() -> None:
    # No reference draws: E2's draw is projected from the live jobs (2,160 W once J2 ends),
    # which in PL1 gives the same decision as the true reference draw.
    inputs = pl()
    assert victims(run(inputs, HorizonPlanner(CONFIG, True, inputs.events))) == [[1], []]


def test_the_window_bounds_the_forecast() -> None:
    # With a 20-minute window E2 (30 minutes after E1's notice) is out of sight.
    inputs = pl()
    blind = forecast(inputs, 3_840, 2_160, horizon_ms=20 * MINUTE)
    assert victims(run(inputs, blind)) == [[2], [2]]


@pytest.mark.parametrize("toy", [toy1, toy2])
def test_both_arms_match_throughput_greedy_without_a_spill(toy: object) -> None:
    # The toys' later events never see a pause spill a job's finish past their start, so
    # every induced cost is zero and the forecast arm's picks equal the myopic ones.
    inputs = toy()  # type: ignore[operator]
    greedy = run(inputs, ThroughputGreedy(CONFIG))
    for planner in (HorizonPlanner(CONFIG, True, inputs.events), HorizonPlanner(CONFIG, False)):
        outcome = run(inputs, planner)
        assert outcome.picks == greedy.picks
        assert outcome.paused == greedy.paused


def test_an_extra_cost_raises_the_denominator_only_when_given() -> None:
    drafts = [JobDraft(1, "A", 8)]
    event = CurtailmentEvent(1, 40 * MINUTE, 50 * MINUTE, 110 * MINUTE, 0)
    view = cluster_view(TWO, drafts, now_ms=40 * MINUTE, event=event)
    job = view.jobs[0]
    plain = greedy_score(
        job, view, 1_680, weight=Decimal(1), deadline_ms=50 * MINUTE, config=CONFIG, fallback=False
    )
    zero = greedy_score(
        job,
        view,
        1_680,
        weight=Decimal(1),
        deadline_ms=50 * MINUTE,
        config=CONFIG,
        fallback=False,
        extra_cost=Decimal(0),
    )
    more = greedy_score(
        job,
        view,
        1_680,
        weight=Decimal(1),
        deadline_ms=50 * MINUTE,
        config=CONFIG,
        fallback=False,
        extra_cost=Decimal(1),
    )
    assert plain == zero > more
    with pytest.raises(ValueError):
        greedy_score(
            job,
            view,
            1_680,
            weight=Decimal(1),
            deadline_ms=50 * MINUTE,
            config=CONFIG,
            fallback=False,
            extra_cost=Decimal(-1),
        )


@given(cluster_views(), st.booleans())
def test_without_later_events_both_arms_return_throughput_greedys_actions(
    view: ClusterView, signal: bool
) -> None:
    greedy = ThroughputGreedy(CONFIG)
    arms = [HorizonPlanner(CONFIG, False)]
    event = view.active_event
    if event is not None:
        # A forecast whose only other event starts before this one ends is out of scope.
        early = replace(event, event_id=event.event_id + 1, end_ms=event.end_ms + 1)
        arms.append(HorizonPlanner(CONFIG, True, (event, early)))
    for planner in arms:
        state = planner.init_state(view.tenants)
        expected_state = greedy.init_state(view.tenants)
        if event is not None and view.now_ms < event.start_ms and signal:
            assert planner.on_signal(view, event, state) == greedy.on_signal(
                view, event, expected_state
            )
        else:
            assert planner.on_headroom(view, state) == greedy.on_headroom(view, expected_state)


@given(cluster_views(), st.integers(1, 600))
def test_a_forecast_is_deterministic_and_input_order_free(view: ClusterView, gap_min: int) -> None:
    event = view.active_event
    if event is None or view.now_ms >= event.start_ms:
        return
    later = CurtailmentEvent(
        event.event_id + 1,
        event.end_ms + gap_min * MINUTE,
        event.end_ms + gap_min * MINUTE,
        event.end_ms + (gap_min + 60) * MINUTE,
        max(0, view.reserved_power_w - 1_000),
    )
    planner = HorizonPlanner(CONFIG, True, (later, event))
    state = planner.init_state(view.tenants)
    actions, after = planner.on_signal(view, event, state)
    assert planner.on_signal(view, event, state) == (actions, after)
    reordered = replace(
        view,
        tenants=tuple(reversed(view.tenants)),
        jobs=tuple(reversed(view.jobs)),
        allocations=tuple(reversed(view.allocations)),
    )
    assert planner.on_signal(reordered, event, state)[0] == actions
    assert HorizonPlanner(CONFIG, True, (event, later)).on_signal(view, event, state)[0] == actions
