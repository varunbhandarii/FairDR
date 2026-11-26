"""The gated headline, end to end: export, load from disk, rebuild, gate and compare.

Each case runs a toy with forked attribution and placebos, exports it and its zero-event
reference as stored runs, reads them back, and evaluates the gated metrics through the
analysis pipeline. The expected values in ``headline/*.csv`` are worked by hand from the
toy instances (A* = Ddir + R + G * I per job and event); none is output of the code:

- Toy 1 with 19 placebos and 19 shakes: B's indirect harm (J4, 3 min) is gated in, by the
  shaken-pair gate (J3 is held for 60 s in both branches at 13 offsets from the event's
  end, each shake keeps I(B) = 1,440,000 > 0: p = 2 / 2^13 = 1/4096) and by the floor
  (p = 1/20), so x_B = (63/180 + 63/30) / 2 = 49/40, as the global difference gives;
- Toy 1 without placebos or shakes, under the gate none: nothing is tested and every pair
  is gated in (G = 1), so J4 keeps its 60 min of direct time and its 3 min of indirect
  harm, x_B = (63/180 + 63/30) / 2 = 49/40 again and nothing is gated out; the shaken
  gate refuses this run rather than gating all of its indirect harm out;
- Toy 3: E1's 3 min of restore after its window is E1's residual, so J1's headline is
  63 + 3 + 65 = 131 min and x_A = 131/600, not the 16/75 of attributed delay alone.

Every toy run is configured with the 10 s slowdown floor, so the default tau and tau passed
as 10,000 ms must give these values and identical output files, byte for byte.
"""

import csv
import hashlib
import io
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from fairdr.config import FairDRConfig, RunConfig
from fairdr.core.engine import EngineInputs, create_sim, digest, observe_jobs, records, run_until
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.headline import analyze_runs, load_folder, write_headline
from fairdr.experiments.identity import make_run_identity
from fairdr.experiments.output import write_result
from fairdr.experiments.single import RunResult
from fairdr.metrics.forked import ForkedMetrics
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import MINUTE_MS, TOY_POWER, toy1, toy3

GOLDEN = Path(__file__).parent / "headline"
SLICE_COLUMNS = (
    "job_id",
    "tenant",
    "user",
    "submit_ms",
    "service_ms",
    "gpus",
    "recorded_nodes",
    "carry_over",
    "state",
)
CASES = {
    "toy1-throughput-greedy-k19": (toy1, "throughput-greedy", "0", 19, "shaken"),
    "toy1-throughput-greedy-k0-ungated": (toy1, "throughput-greedy", "0", 0, "none"),
    "toy3-throughput-greedy-k19": (toy3, "throughput-greedy", "0", 19, "shaken"),
    "toy3-fairdr-eta-1-k19": (toy3, "fairdr", "1", 19, "shaken"),
}


def _slice(inputs: EngineInputs) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(SLICE_COLUMNS)
    for job in inputs.jobs:
        row = (job.job_id, job.tenant, job.user, job.submit_ms, job.service_ms, job.gpus)
        # Every toy job enters at time 0, which the slice format reserves for carry-over.
        writer.writerow((*row, job.nodes, "true", "COMPLETED"))
    return stream.getvalue().encode("utf-8")


def _config(policy: str, eta: str, inputs: EngineInputs, seed: int = 0) -> RunConfig:
    job = inputs.jobs[0]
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
                "stall_ms": job.ckpt_stall_ms,
                "restore_small_ms": job.restore_ms,
                "restore_large_ms": job.restore_ms,
            },
            "policy": {
                "name": policy,
                "scoring": {
                    "eta": eta,
                    "lambda_per_gpu_ms": "0.000001",
                    "slowdown_floor_ms": 10_000,
                },
            },
            "events": [asdict(event) for event in inputs.events],
        }
    )


def _policy(name: str, eta: str) -> CurtailmentPolicy[Any]:
    scoring = FairDRConfig(
        eta=Decimal(eta), lambda_per_gpu_ms=Decimal("0.000001"), slowdown_floor_ms=10_000
    )
    return FairDR(scoring) if name == "fairdr" else ThroughputGreedy(scoring)


def _export(
    root: Path,
    inputs: EngineInputs,
    policy: str,
    eta: str,
    placebos: int | None,
    *,
    seed: int = 0,
    dose: int = 0,
) -> None:
    config = _config(policy, eta, inputs, seed)
    raw = (root.parent / "slice.csv").read_bytes()
    identity = make_run_identity(
        config, git_commit="0" * 40, lockfile=b"lock", inputs_sha256=hashlib.sha256(raw).hexdigest()
    )
    if placebos is None:
        sim = run_until(create_sim(inputs, _policy(policy, eta)), inputs.horizon_ms)
        result = RunResult(
            config, inputs, identity, records(sim), observe_jobs(sim), digest(sim), 0
        )
        write_result(result, root)
        return
    forked = run_attribution(
        inputs,
        _policy(policy, eta),
        window_ms=720 * MINUTE_MS,
        placebos=placebos,
        shakes=placebos,
        dose_placebos=dose,
        root_seed=seed,
    )
    result = RunResult(
        config, inputs, identity, forked.records, forked.observations, forked.final_digest, 0
    )
    write_result(result, root, attribution=forked)


def _values(metrics: ForkedMetrics) -> dict[tuple[str, str], str]:
    run = metrics.run
    values: dict[tuple[str, str], object] = {
        ("M1", run.worst_tenant): run.worst_slowdown,
        ("M2", ""): run.mean_slowdown,
        ("M3_gini", ""): run.gini,
        ("M3_clipped", ""): run.clipped_tenants,
        ("jain", ""): run.jain,
        ("jain_total", ""): run.jain_total,
        ("M4_p95", ""): run.p95_slowdown,
        ("M4_affected_share", ""): run.affected_share,
        ("M4_p95_affected", ""): run.p95_affected_slowdown,
        ("gated_out_share", ""): metrics.gated_out_share,
    }
    for name, table in (
        ("AS", run.attributed_slowdown),
        ("x", run.tenant_slowdown),
        ("Gq", run.attributed_gpu_per_quota_ms),
    ):
        for key, value in table.items():
            values[(name, str(key))] = value
    for test in metrics.tests:
        key = f"{test.event_id}:{test.tenant}"
        values[("I", key)] = test.indirect_gpu_ms
        values[("m", key)] = test.placebo_count
        values[("floor", key)] = "" if test.floor_gpu_ms is None else test.floor_gpu_ms
        values[("testable", key)] = str(test.testable).lower()
        values[("gated_in", key)] = str(test.gated_in).lower()
    for test in metrics.shaken:
        key = f"{test.event_id}:{test.tenant}"
        values[("S_m", key)] = test.shake_count
        values[("S_same", key)] = test.same_sign
        values[("S_p", key)] = "" if test.p_value is None else test.p_value
        values[("S_testable", key)] = str(test.testable).lower()
        values[("S_gated_in", key)] = str(test.gated_in).lower()
    return {key: str(value) for key, value in values.items() if value is not None}


@pytest.mark.parametrize("case", CASES)
def test_the_gated_headline_matches_the_hand_values(case: str, tmp_path: Path) -> None:
    toy, policy, eta, placebos, gate = CASES[case]
    curtailed = toy()
    (tmp_path / "slice.csv").write_bytes(_slice(curtailed))
    results = tmp_path / "results"
    _export(results, curtailed, policy, eta, placebos)
    _export(results, toy(events=False), policy, eta, None)

    runs = load_folder(results)
    if placebos == 0:
        with pytest.raises(ValueError, match="exported without shakes"):
            analyze_runs(runs, runs, tmp_path)
    (headline,) = analyze_runs(runs, runs, tmp_path, gate=gate)
    (explicit,) = analyze_runs(runs, runs, tmp_path, gate=gate, tau_ms=10_000)
    assert headline.metrics.gate == gate
    assert headline.validity.valid
    assert headline.reference.configuration["events"] == []
    assert headline.tau_ms == explicit.tau_ms == 10_000
    with (GOLDEN / f"{case}.csv").open(encoding="utf-8", newline="") as stream:
        expected = {(row["name"], row["key"]): row["value"] for row in csv.DictReader(stream)}
    assert _values(headline.metrics) == expected
    assert _values(explicit.metrics) == expected

    out = tmp_path / "analysis"
    write_headline((headline,), out)
    write_headline((explicit,), tmp_path / "explicit")
    names = sorted(path.name for path in out.iterdir())
    assert names == [
        "paired.csv",
        "runs.csv",
        "summary.json",
        "summary.md",
        "tenants.csv",
        "tests.csv",
    ]
    for name in names:
        assert (out / name).read_bytes() == (tmp_path / "explicit" / name).read_bytes(), name
    with (out / "runs.csv").open(encoding="utf-8", newline="") as stream:
        (row,) = list(csv.DictReader(stream))
    assert (row["M1"], row["worst_tenant"], row["tau_ms"]) == (
        expected[("M1", headline.metrics.run.worst_tenant)],
        headline.metrics.run.worst_tenant,
        "10000",
    )
    # Every toy job runs at least 30 min, so none is shorter than the 10 s floor.
    assert (row["M1_short_jobs"], row["M1_short_share"]) == ("0", "0")
    with pytest.raises(FileExistsError):
        write_headline((headline,), out)


def test_a_run_needs_its_zero_event_reference(tmp_path: Path) -> None:
    curtailed = toy1()
    (tmp_path / "slice.csv").write_bytes(_slice(curtailed))
    _export(tmp_path / "results", curtailed, "throughput-greedy", "0", 0)
    runs = load_folder(tmp_path / "results")
    with pytest.raises(ValueError, match="no zero-event reference"):
        analyze_runs(runs, runs, tmp_path, gate="none")
    # A changed workload slice is refused before anything is evaluated.
    _export(tmp_path / "results", toy1(events=False), "throughput-greedy", "0", None)
    (tmp_path / "slice.csv").write_bytes(_slice(curtailed) + b"\n")
    with pytest.raises(ValueError, match="not the workload the run used"):
        analyze_runs(load_folder(tmp_path / "results"), runs, tmp_path, gate="none")
