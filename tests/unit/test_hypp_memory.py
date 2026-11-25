"""HyPP-style memory horizons: none, a daily reset, exponential decay, and infinite.

Each pick below frees 1,680 W; a 120-minute hold commits 201,600 W·min and a 30-minute
hold 50,400 W·min (x 60,000 in W·ms). Keys are per quota GPU (8 each).
"""

from dataclasses import replace
from decimal import Decimal

import pytest

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.api import ClusterView
from fairdr.policies.baselines import (
    DAY_MS,
    HYPP_DECAY_HALF_LIFE_MS,
    HyPPCumulativeWatts,
    HyPPMemory,
    HyPPState,
    TenantWattTime,
)
from tests.fixtures.micro import MINUTE, TWO_NODES, hm, run, victims
from tests.fixtures.views import JobDraft, cluster_view

CONFIG = FairDRConfig(eta=Decimal(0))
SAME_DAY_THEN_NEXT = ((60, 180), (300, 330), (1_500, 1_530))
"""E1 and E2 on day 0, E3 on day 1 (minute 1,440 onwards)."""
TWO_DAYS_APART = ((60, 180), (2_940, 2_970), (3_060, 3_090))
"""E2's notice comes exactly two days after E1's; E3's two hours after E2's."""


def test_names_and_validation() -> None:
    names = [HyPPCumulativeWatts(CONFIG, memory).name for memory in ("infinite", "none")]
    names += [HyPPCumulativeWatts(CONFIG, memory).name for memory in ("day", "decay")]
    assert names == ["hypp-cumulative-watts", "hypp-no-memory", "hypp-daily-reset", "hypp-decayed"]
    assert HyPPCumulativeWatts(CONFIG).half_life_ms == HYPP_DECAY_HALF_LIFE_MS == 7 * DAY_MS
    with pytest.raises(ValueError):
        HyPPCumulativeWatts(CONFIG, "weekly")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        HyPPCumulativeWatts(CONFIG, "decay", 0)


@pytest.mark.parametrize(
    ("memory", "expected"),
    [
        # Infinite: E2 A (201,600 + 50,400)/8 = 31,500 > B 6,300; E3 A 31,500 > B 12,600.
        ("infinite", [[1], [2], [2]]),
        # None: every event starts from zero, so every single-gang event ties to A.
        ("none", [[1], [1], [1]]),
        # Day: E2 is on E1's day and goes to B; E3 starts on day 1 from zero, tie to A.
        ("day", [[1], [2], [1]]),
    ],
)
def test_reset_horizons(memory: HyPPMemory, expected: list[list[int]]) -> None:
    policy = HyPPCumulativeWatts(CONFIG, memory)
    assert victims(run(hm(SAME_DAY_THEN_NEXT), policy)) == expected


def test_decay_lets_an_old_long_curtailment_fade() -> None:
    # Half-life one day. E1: A commits 201,600 W·min at minute 50. E2 (two days later):
    # A has decayed to exactly a quarter, 50,400; A (50,400 + 50,400)/8 = 12,600 > B 6,300,
    # so B sheds and commits 50,400. E3 (two hours on): both decay by the same factor
    # 2^(-1/12) from 50,400, so the keys tie and A sheds. Infinite memory keeps A at
    # 201,600 and sheds B again.
    decayed = run(hm(TWO_DAYS_APART), HyPPCumulativeWatts(CONFIG, "decay", DAY_MS))
    assert victims(decayed) == [[1], [2], [1]]
    unit = 50_400 * MINUTE
    a, b = (row.committed_w_ms for row in decayed.state.watt_time)
    assert a - b == unit and 0 < b < unit
    assert decayed.state.memory_mark == 3_050 * MINUTE
    infinite = run(hm(TWO_DAYS_APART), HyPPCumulativeWatts(CONFIG))
    assert victims(infinite) == [[1], [2], [2]]
    assert infinite.state.memory_mark is None


def _state(a_w_ms: int, b_w_ms: int, mark: int | None) -> HyPPState:
    rows = (TenantWattTime("A", 8, a_w_ms), TenantWattTime("B", 8, b_w_ms))
    return HyPPState(rows, None, (), False, mark)


def _view(now_min: int, event: CurtailmentEvent) -> ClusterView:
    drafts = (JobDraft(1, "A", 8), JobDraft(2, "B", 8))
    return cluster_view(TWO_NODES, drafts, now_ms=now_min * MINUTE, event=event)


def test_carrying_rules() -> None:
    event = CurtailmentEvent(4, 1_430 * MINUTE, 1_440 * MINUTE, 1_500 * MINUTE, 10**6)
    view = _view(1_430, event)
    state = _state(800, 400, None)
    none = HyPPCumulativeWatts(CONFIG, "none")
    assert none._carried(view, event, state) == _state(0, 0, 4)
    assert none._carried(view, event, _state(800, 400, 4)) == _state(800, 400, 4)
    day = HyPPCumulativeWatts(CONFIG, "day")
    # The event starts at minute 1,440, day 1; a mark of day 1 keeps, day 0 clears.
    assert day._carried(view, event, _state(800, 400, 1)) == _state(800, 400, 1)
    assert day._carried(view, event, _state(800, 400, 0)) == _state(0, 0, 1)
    decay = HyPPCumulativeWatts(CONFIG, "decay", 715 * MINUTE)
    # Without a mark nothing decays; two half-lives later each value is a quarter, floored.
    assert decay._carried(view, event, state) == replace(state, memory_mark=1_430 * MINUTE)
    assert decay._carried(view, event, _state(803, 400, 0)) == _state(200, 100, 1_430 * MINUTE)
    infinite = HyPPCumulativeWatts(CONFIG)
    assert infinite._carried(view, event, state) is state
