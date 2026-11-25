"""The dispatcher's runtime estimates: rules, causality, determinism and the slice pipeline.

Expected values below are derived by hand in the comments; the real-trace vectors were
derived by an independent pandas reimplementation of the rule.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from fairdr.config import RunConfig, SweepConfig, WorkloadConfig
from fairdr.experiments.identity import make_run_identity, sweep_digest
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import (
    LIMIT_MS,
    JobHistory,
    UserHistory,
    history_path,
    read_history,
    scheduler_estimate_ms,
    write_history,
)
from fairdr.workload.helios import materialize_slice

H = 3_600_000
BASE = {"topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]}}


@pytest.mark.parametrize(
    ("rule", "service_ms", "elapsed_ms", "history_ms", "expected"),
    [
        ("recorded", H, 0, None, H),
        ("recorded", 1_300_000_000, 0, None, LIMIT_MS),
        # Running for 3 h with 24 h left: the recorded 27 h less the 3 h already run.
        ("recorded", 24 * H, 3 * H, None, 24 * H),
        ("limit", H, 0, 5 * H, LIMIT_MS),
        ("limit", 24 * H, 3 * H, None, LIMIT_MS - 3 * H),
        ("user-history", H, 0, 5 * H, 5 * H),
        ("user-history", H, 0, None, LIMIT_MS),
        ("user-history", H, 0, 2 * LIMIT_MS, LIMIT_MS),
        # A job that has outlived its estimate is expected to end at once.
        ("user-history", 24 * H, 3 * H, 2 * H, 1),
    ],
)
def test_rules_follow_the_hand_derived_vectors(
    rule, service_ms: int, elapsed_ms: int, history_ms: int | None, expected: int
) -> None:
    estimate = scheduler_estimate_ms(
        rule, service_ms=service_ms, elapsed_ms=elapsed_ms, user_history_ms=history_ms
    )
    assert estimate == expected


@pytest.mark.parametrize(
    ("service_ms", "elapsed_ms", "history_ms"), [(0, 0, None), (1, -1, None), (1, 0, 0)]
)
def test_rules_reject_invalid_inputs(service_ms: int, elapsed_ms: int, history_ms) -> None:
    with pytest.raises(ValueError):
        scheduler_estimate_ms(
            "recorded", service_ms=service_ms, elapsed_ms=elapsed_ms, user_history_ms=history_ms
        )
    with pytest.raises(ValueError, match="Unknown"):
        scheduler_estimate_ms(
            "oracle",  # type: ignore[arg-type]
            service_ms=1,
            elapsed_ms=0,
            user_history_ms=None,
        )


def at(hour: float) -> datetime:
    return datetime(2020, 9, 20) + timedelta(hours=hour)


def test_user_history_takes_the_last_two_jobs_that_ended_strictly_before_submission() -> None:
    history = UserHistory(
        [
            ("u", at(1), 10, 100_000),
            ("u", at(2), 11, 300_000),
            ("u", at(3), 12, 500_000),
            ("v", at(0), 13, 7),
        ]
    )
    assert history.estimate_ms("u", at(0.5)) is None
    assert history.estimate_ms("u", at(1.5)) == 100_000
    assert history.estimate_ms("u", at(2.5)) == 200_000
    # Job 12 ends exactly at the submission, so it does not count yet.
    assert history.estimate_ms("u", at(3)) == 200_000
    assert history.estimate_ms("u", at(4)) == 400_000
    assert history.estimate_ms("w", at(4)) is None
    with pytest.raises(ValueError):
        UserHistory([("u", at(1), 10, 0)])


def test_user_history_breaks_end_time_ties_by_job_id_and_rounds_down() -> None:
    tied = [("u", at(1), 12, 400), ("u", at(1), 10, 100), ("u", at(1), 11, 201)]
    # Ordered by (end, job ID) the last two are jobs 11 and 12: (201 + 400) // 2.
    assert UserHistory(tied).estimate_ms("u", at(2)) == 300
    assert UserHistory(reversed(tied)).estimate_ms("u", at(2)) == 300


finished_jobs = st.lists(
    st.tuples(
        st.sampled_from(["u", "v"]),
        st.integers(0, 48).map(at),
        st.integers(0, 10**6),
        st.integers(1, 10**9),
    ),
    max_size=30,
    unique_by=lambda job: job[2],
)


@given(finished_jobs, st.integers(0, 48).map(at), st.integers(1, 10**9), st.data())
def test_estimates_use_no_information_from_the_future_and_ignore_row_order(
    jobs, submitted: datetime, replacement: int, data: st.DataObject
) -> None:
    estimate = UserHistory(jobs).estimate_ms("u", submitted)
    past = [job for job in jobs if job[1] < submitted]
    assert UserHistory(past).estimate_ms("u", submitted) == estimate
    altered = [job if job[1] < submitted else (*job[:3], replacement) for job in jobs]
    assert UserHistory(altered).estimate_ms("u", submitted) == estimate
    shuffled = data.draw(st.permutations(jobs))
    assert UserHistory(shuffled).estimate_ms("u", submitted) == estimate


def test_history_files_round_trip_and_reject_malformed_rows(tmp_path: Path) -> None:
    path = tmp_path / "slice.scheduler.csv"
    rows = {7: JobHistory(0, None), 3: JobHistory(5_000, 40_000)}
    write_history(path, rows)
    assert path.read_bytes() == b"job_id,elapsed_ms,user_history_ms\n3,5000,40000\n7,0,\n"
    assert read_history(path) == rows
    assert history_path(tmp_path / "slice.csv") == path
    for body in ("job_id,elapsed_ms\n", "job_id,elapsed_ms,user_history_ms\n1,-1,\n"):
        path.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            read_history(path)


RAW_COLUMNS = (
    "job_id",
    "user",
    "vc",
    "gpu_num",
    "cpu_num",
    "node_num",
    "state",
    "submit_time",
    "start_time",
    "end_time",
    "duration",
    "queue",
)


def raw_job(job_id: int, vc: str, user: str, start: str, seconds: int, *, submit=None, gpus=1):
    begin = datetime.fromisoformat(start)
    return {
        "job_id": job_id,
        "user": user,
        "vc": vc,
        "gpu_num": gpus,
        "cpu_num": 4,
        "node_num": 1,
        "state": "COMPLETED",
        "submit_time": submit or start,
        "start_time": start,
        "end_time": str(begin + timedelta(seconds=seconds)),
        "duration": seconds,
        "queue": 0,
    }


# Window 21 to 23 September, tenant A. User u's history: job 1 (3,600 s, ends 19 Sep 11:00),
# job 2 in the dropped vcEhP (7,200 s, ends 19 Sep 14:00), and a CPU job 3 that never counts.
# Users w and x: w has no history; x's three jobs in tenant B all end at 20 Sep 10:00.
TRACE = [
    raw_job(1, "A", "u", "2020-09-19 10:00:00", 3_600),
    raw_job(2, "vcEhP", "u", "2020-09-19 12:00:00", 7_200),
    raw_job(3, "A", "u", "2020-09-19 23:59:00", 60, gpus=0),
    # Running at the window start: submitted 20 Sep 20:00, started 21:00, 27 h long.
    raw_job(4, "A", "u", "2020-09-20 21:00:00", 97_200, submit="2020-09-20 20:00:00"),
    # Queued at the window start.
    raw_job(5, "A", "w", "2020-09-21 01:00:00", 86_400, submit="2020-09-20 23:00:00"),
    raw_job(6, "A", "u", "2020-09-21 00:00:05", 30),
    raw_job(7, "A", "u", "2020-09-21 01:00:00", 30),
    raw_job(8, "A", "u", "2020-09-21 01:00:30", 1_300_000),
    raw_job(9, "A", "u", "2020-09-22 00:00:00", 7),
    raw_job(10, "B", "x", "2020-09-20 09:58:20", 100),
    raw_job(11, "B", "x", "2020-09-20 09:56:40", 200),
    raw_job(12, "B", "x", "2020-09-20 09:53:20", 400),
    raw_job(13, "A", "x", "2020-09-21 02:00:00", 100),
]
# Job 4: jobs 1 and 2 ended before 20 Sep 20:00, (3,600,000 + 7,200,000) // 2; 3 h run.
# Job 6: the same two jobs. Job 7: jobs 2 and 6, (7,200,000 + 30,000) // 2. Job 8 arrives
# the second job 7 ends, so again jobs 2 and 6. Job 9 arrives the second job 4 ends: jobs 6
# and 7. Job 13: x's jobs 11 and 12 by job ID, (200,000 + 400,000) // 2.
EXPECTED_HISTORY = (
    "job_id,elapsed_ms,user_history_ms\n"
    "4,10800000,5400000\n"
    "5,0,\n"
    "6,0,5400000\n"
    "7,0,3615000\n"
    "8,0,3615000\n"
    "9,0,30000\n"
    "13,0,300000\n"
)
EXPECTED_ESTIMATES = {
    "user-history": {
        4: 1,
        5: LIMIT_MS,
        6: 5_400_000,
        7: 3_615_000,
        8: 3_615_000,
        9: 30_000,
        13: 300_000,
    },
    "recorded": {4: 24 * H, 5: 24 * H, 6: 30_000, 7: 30_000, 8: LIMIT_MS, 9: 7_000, 13: 100_000},
    "limit": {4: LIMIT_MS - 3 * H, 5: LIMIT_MS, 6: LIMIT_MS, 7: LIMIT_MS, 8: LIMIT_MS}
    | {9: LIMIT_MS, 13: LIMIT_MS},
}


def materialize(tmp_path: Path, trace=TRACE) -> Path:
    venus = tmp_path / "raw" / "data" / "Venus"
    venus.mkdir(parents=True, exist_ok=True)
    with (venus / "cluster_log.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=RAW_COLUMNS)
        writer.writeheader()
        writer.writerows(trace)
    out = tmp_path / "slice.csv"
    materialize_slice(tmp_path / "raw", "2020-09-21", "2020-09-23", out, tenants=("A",))
    return out


def test_materializer_writes_the_hand_derived_history_beside_an_unchanged_slice(
    tmp_path: Path,
) -> None:
    out = materialize(tmp_path)
    assert history_path(out).read_text(encoding="utf-8") == EXPECTED_HISTORY
    first_slice, first_history = out.read_bytes(), history_path(out).read_bytes()
    assert out.read_text(encoding="utf-8").splitlines()[0] == (
        "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state"
    )
    shuffled = TRACE[7:] + TRACE[:7][::-1]
    again = materialize(tmp_path / "again", shuffled)
    assert again.read_bytes() == first_slice
    assert history_path(again).read_bytes() == first_history


@pytest.mark.parametrize("rule", ["user-history", "recorded", "limit"])
def test_adapter_fills_each_rule_from_the_history_file(tmp_path: Path, rule: str) -> None:
    out = materialize(tmp_path)
    workload = WorkloadConfig.model_validate({"scheduler_estimate": rule})
    adapter = HeliosSliceAdapter({"A": 8}, workload=workload)
    jobs = adapter.load(out, root_seed=3)
    assert {job.job_id: job.scheduler_estimate_ms for job in jobs} == EXPECTED_ESTIMATES[rule]
    assert jobs == adapter.load(out, root_seed=3)


def test_adapter_leaves_estimates_unset_without_a_history_file(tmp_path: Path) -> None:
    out = materialize(tmp_path)
    history_path(out).unlink()
    jobs = HeliosSliceAdapter({"A": 8}).load(out, root_seed=0)
    assert {job.scheduler_estimate_ms for job in jobs} == {None}


@pytest.mark.parametrize(
    "history",
    [
        "job_id,elapsed_ms,user_history_ms\n4,10800000,5400000\n",
        EXPECTED_HISTORY + "99,0,\n",
        EXPECTED_HISTORY.replace("5,0,", "5,1000,"),
        EXPECTED_HISTORY.replace("4,10800000", "4,0"),
    ],
)
def test_adapter_rejects_a_history_file_that_does_not_match_the_slice(
    tmp_path: Path, history: str
) -> None:
    out = materialize(tmp_path)
    history_path(out).write_text(history, encoding="utf-8")
    with pytest.raises(ValueError):
        HeliosSliceAdapter({"A": 8}).load(out, root_seed=0)


def test_configuration_offers_three_rules_and_defaults_to_user_history() -> None:
    assert WorkloadConfig().scheduler_estimate == "user-history"
    with pytest.raises(ValidationError):
        WorkloadConfig.model_validate({"scheduler_estimate": "oracle"})


def run_id(config: RunConfig) -> str:
    return make_run_identity(
        config, git_commit="a" * 40, lockfile=b"lock", inputs_sha256="b" * 64
    ).run_id


# Identities computed before the estimate rule existed.
LEGACY_RUN_IDS = {
    None: "a1ca849922d63f6a3b1eeea290e61b2abe14c1ce72b6c54d041cab5108f9823b",
    ("prediction_error", "0.25"): (
        "d4cbf4c6a6b183ca28d896f0d50c7c72999ae0ddc569efb59af5263f1224c697"
    ),
    ("heavy_tail", True): "402a8338ea7871a3e4929939e93be5d2e88413c2d8f00d3adce166c736365c98",
    ("early_termination", True): (
        "0d2d4cd9a9b2471b18301e7b0b76f521e90ebfe1d6ed3396213993f4385c7f46"
    ),
}


@pytest.mark.parametrize("rule", ["user-history", "recorded", "limit"])
@pytest.mark.parametrize("setting", list(LEGACY_RUN_IDS))
def test_estimate_rule_stays_out_of_the_identity_while_dispatch_ignores_it(
    setting, rule: str
) -> None:
    workload: dict[str, object] = {"scheduler_estimate": rule}
    if setting is not None:
        workload[setting[0]] = setting[1]
    config = RunConfig.model_validate({**BASE, "workload": workload})
    assert run_id(config) == LEGACY_RUN_IDS[setting]


def test_sweep_identity_is_unchanged_by_the_estimate_rule() -> None:
    sweep = {"base": BASE, "seeds": [0], "grid": {"workload.prediction_error": ["0", "0.25"]}}
    legacy = "acc3b963abeb2008cd7e3cfdc6a15a8529d12cf75fd4f6d5c8d5e5e6492de05c"
    assert sweep_digest(SweepConfig.model_validate(sweep)) == legacy
    with_rule = {**sweep, "base": {**BASE, "workload": {"scheduler_estimate": "limit"}}}
    assert sweep_digest(SweepConfig.model_validate(with_rule)) == legacy


def test_engine_inputs_reject_nonpositive_estimates(tmp_path: Path) -> None:
    out = materialize(tmp_path)
    config = RunConfig.model_validate(
        {
            "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]},
            "horizon_ms": 4 * LIMIT_MS,
        }
    )
    jobs = HeliosSliceAdapter.for_config(config).load(out, root_seed=0)
    build_engine_inputs(config, jobs, ())
    from dataclasses import replace

    broken = (replace(jobs[0], scheduler_estimate_ms=0), *jobs[1:])
    with pytest.raises(ValueError, match="scheduler_estimate_ms"):
        build_engine_inputs(config, broken, ())


# Derived by an independent pandas reimplementation over the pinned archive.
REAL_HISTORY = {
    750196: JobHistory(1_175_456_000, 671_958_500),
    763055: JobHistory(0, 186_000),
    765469: JobHistory(0, 93_000),
    771650: JobHistory(0, 520_000),
    801186: JobHistory(0, 25_500),
}


@pytest.mark.data
def test_full_window_history_matches_the_independent_derivation(tmp_path: Path) -> None:
    raw = Path(__file__).resolve().parents[2] / "data" / "raw" / "helios"
    if not (raw / "data" / "Venus" / "cluster_log.csv").is_file():
        pytest.skip("The Helios archive is not extracted under data/raw/helios")
    out = tmp_path / "venus_full.csv"
    materialize_slice(raw, "2020-09-01 00:00:00", "2020-09-27 00:00:00", out, top_k=100)
    history = read_history(history_path(out))
    assert len(history) == 23_997
    assert {job_id: history[job_id] for job_id in REAL_HISTORY} == REAL_HISTORY
