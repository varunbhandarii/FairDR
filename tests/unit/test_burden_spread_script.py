"""The analysis script end to end on exported Toy 1 runs, read back from disk."""

import csv
import hashlib
import importlib.util
import io
import json
from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fairdr.config import RunConfig
from fairdr.core.engine import EngineInputs, create_sim, digest, observe_jobs, records, run_until
from fairdr.experiments.identity import make_run_identity
from fairdr.metrics.stored import load_runs
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import TOY_POWER, toy1

SCRIPT = Path(__file__).parents[2] / "scripts" / "analyze_burden_spread.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_burden_spread", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _slice(inputs: EngineInputs) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(_script().SLICE_COLUMNS)
    for job in inputs.jobs:
        state = "CANCELLED" if job.job_id == 2 else "COMPLETED"
        row = (job.job_id, job.tenant, job.user, job.submit_ms, job.service_ms, job.gpus)
        writer.writerow((*row, job.nodes, "false", state))
    return stream.getvalue().encode("utf-8")


def _config(
    seed: int, policy: str, inputs: EngineInputs, workload: dict[str, Any] | None = None
) -> RunConfig:
    return RunConfig.model_validate(
        {
            "root_seed": seed,
            "workload_path": "slice.csv",
            "horizon_ms": inputs.horizon_ms,
            "topology": {
                "tenants": [
                    {"tenant": t.tenant, "quota_gpus": t.quota_gpus, "node_ids": list(t.node_ids)}
                    for t in inputs.tenants
                ]
            },
            "power": asdict(TOY_POWER),
            "checkpoint": {
                "interval_ms": None,
                "stall_ms": 60_000,
                "restore_small_ms": 120_000,
                "restore_large_ms": 120_000,
            },
            "policy": {"name": policy, "scoring": {"eta": "1"}},
            "workload": workload or {},
            "events": [asdict(event) for event in inputs.events],
        }
    )


def _export(
    root: Path,
    seed: int,
    policy: str,
    inputs: EngineInputs,
    raw: bytes,
    workload: dict[str, Any] | None = None,
) -> Any:
    output = pytest.importorskip("fairdr.experiments.output")
    single = pytest.importorskip("fairdr.experiments.single")
    config = _config(seed, policy, inputs, workload)
    instance: Any = (FairDR if policy == "fairdr" else ThroughputGreedy)(config.policy.scoring)
    try:
        sim = run_until(create_sim(inputs, instance), inputs.horizon_ms)
    except NotImplementedError as error:
        pytest.skip(f"Not implemented yet: {error}")
    identity = make_run_identity(
        config,
        git_commit="0" * 40,
        lockfile=b"lock",
        inputs_sha256=hashlib.sha256(raw).hexdigest(),
    )
    result = single.RunResult(
        config, inputs, identity, records(sim), observe_jobs(sim), digest(sim), 0
    )
    output.write_result(result, root)
    return result


def test_analysis_of_exported_toy_runs(tmp_path: Path) -> None:
    script = _script()
    curtailed = toy1()
    reference = replace(curtailed, events=())
    raw = _slice(curtailed)
    results = tmp_path / "results"
    for seed in (0, 1):
        _export(results, seed, "throughput-greedy", reference, raw)
        _export(results, seed, "throughput-greedy", curtailed, raw)
        _export(results, seed, "fairdr", curtailed, raw)

    runs = load_runs(results)
    assert len(runs) == 6
    analysis = script.analyze(runs, raw, seeds=[0, 1], identity_passed=True, required_seeds=2)
    decision = analysis["decision"]
    # x_A = 0 and x_B = 49/40, so S = (49/40) / (49/80) = 2 in every seed.
    assert [r.ratio for r in analysis["results"]["throughput-greedy"]] == [2, 2]
    assert (decision.outcome, decision.mean_ratio, decision.lower) == ("GO", 2, 2.0)
    greedy = analysis["results"]["throughput-greedy"][0]
    assert greedy.m1 == Fraction(49, 40)
    # Without the CANCELLED J2, A's exposure is J1 alone, which is unharmed.
    assert greedy.ratio_without_cancelled == 2
    assert greedy.direct_by_event == {1: {"A": 0, "B": 123 * 60_000}}
    assert greedy.repeat_victim is None
    assert analysis["invalid_runs"] == []

    out = tmp_path / "analysis"
    script.write_outputs(analysis, out)
    assert sorted(path.name for path in out.iterdir()) == [
        "seeds.csv",
        "summary.json",
        "summary.md",
        "tenants.csv",
    ]
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["decision"]["outcome"] == "GO"
    assert summary["decision"]["mean_ratio"] == "2/1"
    # Both policies pause J3 in Toy 1, so M1 ties in every seed: no test is run.
    inference = summary["indicator_m1_inference"]
    assert inference["identical"] is True and inference["permutation"] is None
    assert analysis["indicator_m1_inference"].zeros == 2
    # S = 2 in both seeds: both resampling intervals collapse onto it.
    bca, boot_t = analysis["ratio_intervals"]
    assert (bca.lower, bca.upper) == (boot_t.lower, boot_t.upper) == (2.0, 2.0)
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "identical on M1, and no test or interval is computed" in text
    assert "| bootstrap-t 95% interval (sensitivity) | [2.000000, 2.000000] |" in text
    with pytest.raises(FileExistsError):
        script.write_outputs(analysis, out)


def test_exports_read_back_exactly(tmp_path: Path) -> None:
    curtailed = toy1()
    exported = _export(tmp_path, 0, "fairdr", curtailed, _slice(curtailed))
    (run,) = load_runs(tmp_path)
    assert run.records == exported.records
    assert run.observations == exported.observations
    assert run.records.charges and run.records.transitions


def test_runs_from_another_slice_or_missing_seeds_are_rejected(tmp_path: Path) -> None:
    script = _script()
    curtailed = toy1()
    raw = _slice(curtailed)
    results = tmp_path / "results"
    _export(results, 0, "throughput-greedy", replace(curtailed, events=()), raw)
    _export(results, 0, "throughput-greedy", curtailed, raw)
    _export(results, 0, "fairdr", curtailed, raw)
    runs = load_runs(results)
    with pytest.raises(ValueError, match="different workload slice"):
        script.analyze(runs, raw + b"\n", seeds=[0], identity_passed=True)
    with pytest.raises(ValueError, match="Expected seeds"):
        script.analyze(runs, raw, seeds=[0, 1], identity_passed=True, required_seeds=2)
    with pytest.raises(ValueError, match="has no fairdr run"):
        script.analyze(
            [run for run in runs if run.policy != "fairdr"], raw, seeds=[0], identity_passed=True
        )


def test_runs_with_arrival_shaking_are_rejected(tmp_path: Path) -> None:
    # The analysis reads submit times from the seed-free slice, which shaking would move.
    script = _script()
    curtailed = toy1()
    raw = _slice(curtailed)
    results = tmp_path / "results"
    shake = {"arrival_shake": True}
    _export(results, 0, "throughput-greedy", replace(curtailed, events=()), raw, shake)
    _export(results, 0, "throughput-greedy", curtailed, raw, shake)
    _export(results, 0, "fairdr", curtailed, raw, shake)
    with pytest.raises(ValueError, match="arrival shaking"):
        script.analyze(load_runs(results), raw, seeds=[0], identity_passed=True)
