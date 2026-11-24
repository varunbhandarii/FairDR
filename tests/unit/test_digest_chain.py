"""The digest folds the log into a chained hash: its value depends on the records, not on
when they were folded, and a snapshot's branches digest only their own records."""

from dataclasses import replace

from fairdr.core.engine import create_sim, digest, fork, records, run_until, snapshot
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.api import Pause
from tests.fixtures.engine_cases import Scripted, inputs, job

INPUTS = inputs(
    (
        job(1, "A", service_ms=50_000, gpus=8, interval_ms=7_000, stall_ms=500),
        job(2, "A", submit_ms=3_000, service_ms=40_000, gpus=8),
        job(3, "B", submit_ms=5_000, service_ms=60_000, gpus=4, restore_ms=1_000),
    ),
    {"A": (0, 1), "B": (2,)},
    events=(CurtailmentEvent(1, 10_000, 20_000, 40_000, 3_000),),
    horizon_ms=200_000,
)
POLICY = Scripted(signal=((1, (Pause(3),)),), resume_after_events=True)


def test_the_digest_does_not_depend_on_when_records_are_folded() -> None:
    once = create_sim(INPUTS, POLICY)
    run_until(once, 150_000)
    often = create_sim(INPUTS, POLICY)
    for cut in range(0, 150_001, 7_500):
        run_until(often, cut)
        digest(often)
        snapshot(often)
    assert records(often) == records(once)
    assert digest(often) == digest(once)


def test_a_branch_folds_only_its_own_records() -> None:
    sim = create_sim(INPUTS, POLICY)
    run_until(sim, 9_999)
    snap = snapshot(sim)
    folded = len(sim._transitions) + len(sim._charges) + len(sim._violations)
    assert sum(sim._log_cursor) == folded
    branch = fork(snap)
    assert branch._log_hash == sim._log_hash and sum(branch._log_cursor) == folded
    run_until(branch, 150_000)
    run_until(sim, 150_000)
    assert digest(branch) == digest(sim)


def test_the_chain_commits_to_every_record() -> None:
    first, second = create_sim(INPUTS, POLICY), create_sim(INPUTS, POLICY)
    run_until(first, 150_000)
    run_until(second, 150_000)
    record = second._transitions[3]
    second._transitions[3] = replace(record, power_after_w=record.power_after_w + 1)
    assert digest(first) != digest(second)
