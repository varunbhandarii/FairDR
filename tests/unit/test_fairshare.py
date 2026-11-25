"""The 1/N-share reference: demand-weighted contention, Themis's ideal and exactness."""

from dataclasses import replace
from fractions import Fraction

import pytest

from fairdr.metrics.fairshare import fair_share_ideals, ideal_finish_ms, mean_load
from fairdr.model.inputs import TenantSpec
from fairdr.model.records import JobObservation, JobState
from tests.fixtures.toys import MINUTE_MS as M
from tests.fixtures.toys import toy1, toy3


def _finished(job_id: int, tenant: str, gpus: int, finish: int | None) -> JobObservation:
    state = JobState.DONE if finish is not None else JobState.QUEUED
    return JobObservation(job_id, tenant, gpus, state, 0, 0, 0, None, finish, ())


def test_mean_load_averages_covering_weights() -> None:
    intervals = [(0, 10, 2), (5, 20, 4), (30, 40, 8)]
    # Over [0, 20): 2 * 10 + 4 * 15 = 80 GPU-ms in 20 ms.
    assert mean_load(intervals, 0, 20) == 4
    assert mean_load(intervals, 20, 30) == 0
    assert mean_load(intervals, 8, 12) == Fraction(2 * 2 + 4 * 4, 4)
    with pytest.raises(ValueError):
        mean_load(intervals, 5, 5)


def test_ideal_finish_is_never_faster_than_running_alone() -> None:
    assert ideal_finish_ms(100, 60, Fraction(1, 2)) == 160
    assert ideal_finish_ms(100, 60, Fraction(13, 7)) == 100 + Fraction(60 * 13, 7)
    with pytest.raises(ValueError):
        ideal_finish_ms(0, -1, Fraction(1))


def test_toy1_ideals_match_the_hand_values() -> None:
    # Reference: J1 0-120 and J2 0-60 in A (8 GPUs); J3 0-180 then J4 180-210 in B (8 GPUs).
    inputs = toy1(events=False)
    finishes = {1: 120, 2: 60, 3: 180, 4: 210}
    reference = [
        _finished(job.job_id, job.tenant, job.gpus, finishes[job.job_id] * M) for job in inputs.jobs
    ]
    ideals = fair_share_ideals(inputs.jobs, inputs.tenants, reference, inputs.horizon_ms)
    # J1: (8 * 60 + 4 * 60) / 120 = 6 GPUs of 8; J2: 8 of 8; both run as if alone.
    assert (ideals[1].load_gpus, ideals[1].contention, ideals[1].ideal_ms) == (
        6,
        Fraction(3, 4),
        120 * M,
    )
    assert (ideals[2].contention, ideals[2].ideal_ms) == (1, 60 * M)
    # J3 shares B with the queued J4 throughout: 16 GPUs of 8, twice its runtime.
    assert (ideals[3].contention, ideals[3].ideal_ms) == (2, 360 * M)
    # J4: (16 * 180 + 8 * 30) / 210 = 104/7 GPUs, contention 13/7.
    assert (ideals[4].contention, ideals[4].ideal_ms) == (Fraction(13, 7), Fraction(30 * 13 * M, 7))


def test_equal_sizes_give_themis_and_fitting_gangs_run_unslowed() -> None:
    # Toy 3: J1 (14 GPUs) and J2 (2 GPUs) fill A's 16 GPUs together: contention 1, so
    # neither is slowed, where an equal 1/N split would give J1 8 GPUs and 7/4 its runtime.
    inputs = toy3(events=False)
    reference = [_finished(job.job_id, job.tenant, job.gpus, 300 * M) for job in inputs.jobs]
    ideals = fair_share_ideals(inputs.jobs, inputs.tenants, reference, inputs.horizon_ms)
    assert [ideals[j].ideal_ms for j in (1, 2, 3)] == [300 * M] * 3
    # Three equal 2-GPU jobs present together on A's 16 GPUs is no contention; on a
    # 4-GPU partition it is N g / q = 3 * 2 / 4, exactly Themis's 1/N share.
    jobs = tuple(replace(inputs.jobs[1], job_id=k) for k in (1, 2, 3))
    present = [_finished(k, "A", 2, 300 * M) for k in (1, 2, 3)]
    for quota, factor in ((16, 1), (4, Fraction(3, 2))):
        tenant = (TenantSpec("A", quota, (0, 1)),)
        ideals = fair_share_ideals(jobs, tenant, present, inputs.horizon_ms)
        assert {ideals[k].ideal_ms for k in (1, 2, 3)} == {300 * M * factor}


def test_an_unfinished_reference_job_counts_until_the_horizon() -> None:
    inputs = toy1(events=False)
    finishes = {1: 120 * M, 2: 60 * M, 3: None, 4: None}
    reference = [
        _finished(job.job_id, job.tenant, job.gpus, finishes[job.job_id]) for job in inputs.jobs
    ]
    ideals = fair_share_ideals(inputs.jobs, inputs.tenants, reference, 300 * M)
    # J3 and J4 are both present over [0, 300): 16 GPUs of 8.
    assert ideals[3].contention == ideals[4].contention == 2
    with pytest.raises(ValueError):
        fair_share_ideals(inputs.jobs, inputs.tenants, reference[:3], 300 * M)
