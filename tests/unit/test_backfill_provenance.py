"""EASY dispatch binds its estimate rule and the scheduler history it reads into identity."""

import hashlib
import json
from pathlib import Path

import pytest

from fairdr.config import RunConfig, SweepConfig
from fairdr.experiments import single, sweep
from fairdr.experiments.headline import find_reference, rebuild_inputs
from fairdr.experiments.identity import canonical_config, make_run_identity
from fairdr.metrics.stored import StoredRun, load_run
from fairdr.model.records import SimRecords
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import LIMIT_MS, history_path

COMMIT = "a" * 40
LOCK = b"lock"
RULES = ("user-history", "recorded", "limit")
SLICE = (
    "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
    "1,A,u,0,4000000,8,1,true,COMPLETED\n"
    "2,A,u,1000,2000000,4,1,false,COMPLETED\n"
    "3,A,u,2000,1000000,4,1,false,COMPLETED\n"
)
# Job 1 has run for an hour when the window opens.
HISTORY = "job_id,elapsed_ms,user_history_ms\n1,3600000,\n2,0,3000000\n3,0,500000\n"
HISTORY_SHA256 = hashlib.sha256(HISTORY.encode()).hexdigest()
SLICE_SHA256 = hashlib.sha256(SLICE.encode()).hexdigest()


def config(dispatch: str = "easy", rule: str = "user-history") -> RunConfig:
    return RunConfig.model_validate(
        {
            "workload_path": "slice.csv",
            "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]},
            "power": {"drain_empty_nodes": False},
            "checkpoint": {"interval_ms": None},
            "engine": {"dispatch": dispatch},
            "workload": {"scheduler_estimate": rule},
            "horizon_ms": 40_000_000,
        }
    )


def identity(run: RunConfig, history_sha256: str | None = None):
    return make_run_identity(
        run,
        git_commit=COMMIT,
        lockfile=LOCK,
        inputs_sha256=SLICE_SHA256,
        history_sha256=history_sha256,
    )


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    root.mkdir()
    (root / "slice.csv").write_text(SLICE, encoding="utf-8", newline="")
    history_path(root / "slice.csv").write_text(HISTORY, encoding="utf-8", newline="")
    monkeypatch.setattr(sweep, "checkout", lambda: (root, COMMIT, LOCK))
    return root


def test_fifo_identity_ignores_the_rule_and_takes_no_history() -> None:
    canonical = {canonical_config(config("fifo", rule)) for rule in RULES}
    assert len(canonical) == 1
    assert b"dispatch" not in next(iter(canonical))
    assert b"scheduler_estimate" not in next(iter(canonical))
    assert identity(config("fifo")).history_sha256 is None
    with pytest.raises(ValueError, match="history_sha256"):
        identity(config("fifo"), HISTORY_SHA256)


def test_easy_identity_carries_the_rule_and_the_history_hash() -> None:
    for rule in RULES:
        document = json.loads(canonical_config(config("easy", rule)))
        assert document["engine"]["dispatch"] == "easy"
        assert document["workload"]["scheduler_estimate"] == rule
    run_ids = {identity(config("easy", rule), HISTORY_SHA256).run_id for rule in RULES}
    assert len(run_ids) == len(RULES)
    bound = identity(config(), HISTORY_SHA256)
    assert bound.history_sha256 == HISTORY_SHA256
    assert bound.run_id != identity(config(), "c" * 64).run_id
    assert bound.run_id != identity(config("fifo")).run_id
    with pytest.raises(ValueError, match="history_sha256"):
        identity(config())
    with pytest.raises(ValueError, match="history_sha256"):
        identity(config(), "not a hash")


@pytest.mark.parametrize("rule", RULES)
def test_easy_dispatch_without_the_history_file_is_an_error(data: Path, rule: str) -> None:
    run = config("easy", rule)
    jobs = HeliosSliceAdapter.for_config(run).load(data / "slice.csv", root_seed=0)
    history_path(data / "slice.csv").unlink()
    with pytest.raises(ValueError, match="history"):
        HeliosSliceAdapter.for_config(run).load(data / "slice.csv", root_seed=0)
    with pytest.raises(ValueError, match="history"):
        single.history_bytes(data, run)
    with pytest.raises(ValueError, match="history"):
        single.prepare(run, jobs, (), provenance=single.Provenance(COMMIT, LOCK, SLICE.encode()))
    sweep_config = SweepConfig.model_validate({"base": run, "seeds": [0]})
    with pytest.raises(ValueError, match="history"):
        sweep.plan(
            sweep_config, git_commit=COMMIT, lockfile=LOCK, workload_sha256=lambda _: SLICE_SHA256
        )
    with pytest.raises(ValueError, match="history"):
        sweep.run_sweep(sweep_config, data / "out", workers=1, data_root=data)


def test_fifo_dispatch_needs_no_history_file(data: Path) -> None:
    history_path(data / "slice.csv").unlink()
    run = config("fifo")
    jobs = HeliosSliceAdapter.for_config(run).load(data / "slice.csv", root_seed=0)
    assert {job.scheduler_estimate_ms for job in jobs} == {None}
    assert single.history_bytes(data, run) is None
    prepared = single.prepare(
        run, jobs, (), provenance=single.Provenance(COMMIT, LOCK, SLICE.encode(), b"ignored")
    )
    assert prepared.identity == identity(run)


def test_the_limit_rule_reads_the_elapsed_time_of_running_jobs(data: Path) -> None:
    jobs = HeliosSliceAdapter.for_config(config("easy", "limit")).load(
        data / "slice.csv", root_seed=0
    )
    assert [job.scheduler_estimate_ms for job in jobs] == [LIMIT_MS - 3_600_000, *[LIMIT_MS] * 2]


def test_a_stored_easy_run_records_and_checks_its_history(data: Path, tmp_path: Path) -> None:
    sweep_config = SweepConfig.model_validate({"base": config(), "seeds": [0]})
    index = sweep.run_sweep(sweep_config, tmp_path / "out", workers=1, data_root=data)
    folder = next(path for path in index.parent.iterdir() if path.is_dir())
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = identity(RunConfig.model_validate(manifest["configuration"]), HISTORY_SHA256)
    assert manifest["identity"]["history_sha256"] == HISTORY_SHA256
    assert manifest["identity"]["run_id"] == expected.run_id
    stored = load_run(folder)
    assert stored.history_sha256 == HISTORY_SHA256
    rebuild_inputs(stored, data)
    history_path(data / "slice.csv").write_text(
        HISTORY.replace("3000000", "3000001"), encoding="utf-8", newline=""
    )
    with pytest.raises(ValueError, match="scheduler history"):
        rebuild_inputs(stored, data)
    replanned = sweep.plan(
        sweep_config,
        git_commit=COMMIT,
        lockfile=LOCK,
        workload_sha256=lambda _: SLICE_SHA256,
        history_sha256=lambda path: hashlib.sha256(
            history_path(data / path).read_bytes()
        ).hexdigest(),
    )
    assert replanned[0].run_id != expected.run_id


def test_a_stored_fifo_run_has_no_history_entry(data: Path, tmp_path: Path) -> None:
    sweep_config = SweepConfig.model_validate({"base": config("fifo"), "seeds": [0]})
    index = sweep.run_sweep(sweep_config, tmp_path / "out", workers=1, data_root=data)
    folder = next(path for path in index.parent.iterdir() if path.is_dir())
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert "history_sha256" not in manifest["identity"]
    stored = RunConfig.model_validate(manifest["configuration"])
    assert manifest["identity"]["run_id"] == identity(stored).run_id
    assert load_run(folder).history_sha256 is None


def stored(name: str, run: RunConfig, history_sha256: str | None, events: bool) -> StoredRun:
    configuration = run.model_dump(mode="json")
    if events:
        configuration["events"] = [
            {"event_id": 1, "notice_ms": 0, "start_ms": 1, "end_ms": 2, "target_w": 1}
        ]
    found = {"run_id": name * 64, "inputs_sha256": SLICE_SHA256}
    if history_sha256 is not None:
        found["history_sha256"] = history_sha256
    return StoredRun(
        Path(name),
        {"configuration": configuration, "identity": found},
        SimRecords((), (), ()),
        (),
    )


def test_an_easy_run_pairs_only_with_a_reference_of_its_rule_and_history() -> None:
    run = stored("a", config(), HISTORY_SHA256, events=True)
    references = [
        stored("b", config("easy", "recorded"), HISTORY_SHA256, events=False),
        stored("c", config(), "c" * 64, events=False),
        stored("d", config("fifo"), None, events=False),
        stored("e", config(), HISTORY_SHA256, events=False),
    ]
    assert find_reference(run, references).path == Path("e")
    fifo = stored("f", config("fifo", "limit"), None, events=True)
    assert find_reference(fifo, references).path == Path("d")
