from dataclasses import replace
from decimal import Decimal
from typing import Any

import pytest

from fairdr.config import FairDRConfig
from fairdr.model.records import DirectCharge
from fairdr.policies.api import Pause, Resume
from fairdr.policies.fairdr import FairDR
from tests.policy_cases import MINUTE, toy1, toy2


def charge(
    identifier: int,
    job_id: int,
    tenant: str,
    kind: Any,
    start: int,
    end: int,
    gpus: int,
    duration: int | None = None,
) -> DirectCharge:
    duration = end - start if duration is None else duration
    return DirectCharge(
        identifier, 1, job_id, tenant, kind, start, end, duration, gpus, duration * gpus
    )


def test_toy1_quota_cap_counts_pause_plus_defer_once_and_restore_in_full() -> None:
    value = toy1()
    policy = FairDR(FairDRConfig())
    state = policy.init_state(tuple(reversed(value.tenants)))
    for record in (
        charge(1, 3, "B", "signal_checkpoint", 49 * MINUTE, 50 * MINUTE, 8),
        charge(2, 3, "B", "pause", 50 * MINUTE, 110 * MINUTE, 8),
        charge(3, 4, "B", "defer", 50 * MINUTE, 110 * MINUTE, 8),
        charge(4, 3, "B", "restore", 110 * MINUTE, 112 * MINUTE, 8),
    ):
        state = policy.on_charge(record, state)
    assert [(entry.tenant, entry.charged_gpu_ms) for entry in state.debts] == [
        ("A", 0),
        ("B", 30_240_000),
    ]
    assert state.debts[1].charged_gpu_ms // state.debts[1].quota_gpus == 3_780_000


def test_partial_quota_overlap_and_rollback_do_not_reset_interval() -> None:
    policy = FairDR(FairDRConfig())
    state = policy.init_state(toy1().tenants)
    state = policy.on_charge(charge(1, 1, "A", "pause", 0, 10, 4), state)
    state = policy.on_charge(charge(2, 1, "A", "rollback", 10, 10, 4, duration=100), state)
    state = policy.on_charge(charge(3, 2, "A", "defer", 0, 10, 6), state)
    assert state.debts[0].charged_gpu_ms == 480
    assert state.interval_usage[0].counted_gpus == 8
    assert state.interval_usage[0].interval_start_ms == 0


@pytest.mark.parametrize(
    "changes",
    [
        {"record_id": 1},
        {"record_id": 0},
        {"gpu_ms": 2},
        {"tenant": "missing"},
        {"duration_ms": -1},
        {"interval_end_ms": 5},
        {"kind": "unknown"},
        {"gpus": 0},
    ],
)
def test_invalid_charge_is_rejected_without_mutating_state(changes: dict[str, Any]) -> None:
    policy = FairDR(FairDRConfig())
    state = policy.on_charge(
        charge(1, 1, "A", "pause", 0, 10, 4), policy.init_state(toy1().tenants)
    )
    record = replace(charge(2, 1, "A", "pause", 10, 20, 4), **changes)
    with pytest.raises(ValueError):
        policy.on_charge(record, state)
    assert state.last_charge_record_id == 1
    assert state.debts[0].charged_gpu_ms == 40


def test_misaligned_overlapping_intervals_fail_instead_of_double_counting() -> None:
    policy = FairDR(FairDRConfig())
    state = policy.on_charge(
        charge(1, 1, "A", "pause", 0, 10, 4), policy.init_state(toy1().tenants)
    )
    with pytest.raises(ValueError, match="aligned"):
        policy.on_charge(charge(2, 2, "A", "defer", 5, 15, 4), state)


@pytest.mark.parametrize("eta,second,third", [("0", 1, 1), ("0.1", 1, 1), ("1", 2, 1)])
def test_toy2_weights_switch_victim_and_use_quota_normalized_debt(
    eta: str,
    second: int,
    third: int,
) -> None:
    value = toy2()
    policy = FairDR(FairDRConfig(eta=Decimal(eta)))
    state = policy.init_state(value.tenants)
    assert value.active_event is not None
    assert policy.on_signal(value, value.active_event, state)[0] == [Pause(1)]
    state = policy.on_charge(charge(1, 1, "A", "pause", 60 * MINUTE, 120 * MINUTE, 16), state)
    assert policy.on_signal(value, value.active_event, state)[0] == [Pause(second)]
    state = policy.on_charge(
        charge(
            2,
            second,
            "A" if second == 1 else "B",
            "pause",
            180 * MINUTE,
            240 * MINUTE,
            16 if second == 1 else 8,
        ),
        state,
    )
    assert policy.on_signal(value, value.active_event, state)[0] == [Pause(third)]


def test_active_overcap_callback_never_requests_resume() -> None:
    value = toy1()
    value = replace(value, now_ms=50 * MINUTE, cap_w=2688)
    policy = FairDR(FairDRConfig())
    actions, _ = policy.on_headroom(value, policy.init_state(value.tenants))
    assert actions and all(isinstance(action, Pause) for action in actions)
    assert not any(isinstance(action, Resume) for action in actions)
