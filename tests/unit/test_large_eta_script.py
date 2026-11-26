"""The large-eta analysis script's zero-event reference keeps the run's engine settings."""

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import ModuleType

from fairdr.config import RunConfig
from fairdr.core import engine
from fairdr.experiments.inputs import build_engine_inputs
from fairdr.experiments.single import Provenance, prepare, simulate
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.fairdr import FairDR
from fairdr.workload.adapter import HeliosSliceAdapter
from fairdr.workload.estimates import history_path

SCRIPT = Path(__file__).parents[2] / "scripts" / "analyze_large_eta.py"
SLICE = (
    "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
    "1,A,u,1000,4000000,4,1,false,COMPLETED\n"
    "2,A,u,2000,1000000,8,1,false,COMPLETED\n"
    "3,A,u,3000,600000,4,1,false,COMPLETED\n"
)
HISTORY = "job_id,elapsed_ms,user_history_ms\n1,0,4000000\n2,0,1000000\n3,0,600000\n"
"""Job 3 fits beside job 1 and ends before job 1's estimated end, so EASY backfills it
past job 2, the 8-GPU head, while FIFO keeps it behind that head."""


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_large_eta", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_reference_keeps_easy_dispatch_as_a_sweep_reference_does(tmp_path: Path) -> None:
    script = _script()
    path = tmp_path / "slice.csv"
    path.write_text(SLICE, encoding="utf-8", newline="")
    history_path(path).write_text(HISTORY, encoding="utf-8", newline="")
    base = RunConfig.model_validate(
        {
            "workload_path": "slice.csv",
            "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]},
            "checkpoint": {"interval_ms": None},
            "engine": {"dispatch": "easy", "deferred_backfill": "reserved"},
            "horizon_ms": 40_000_000,
        }
    )
    config = script.configured(base, 0, "least-debt-first")
    jobs = HeliosSliceAdapter.for_config(config).load(path, root_seed=0)
    inputs = build_engine_inputs(
        config, jobs, (CurtailmentEvent(1, 600_000, 1_200_000, 1_800_000, 0),)
    )

    # run_sweep --reference prepares each run with an empty calendar and simulates it.
    provenance = Provenance("0" * 40, b"lock", path.read_bytes(), history_path(path).read_bytes())
    expected = simulate(prepare(config, jobs, (), provenance=provenance)).observations
    assert script.reference_observations(inputs, config) == expected

    fifo = replace(inputs, events=(), dispatch="fifo", deferred_backfill="blocked")
    sim = engine.create_sim(fifo, FairDR(config.policy.scoring))
    engine.run_until(sim, fifo.horizon_ms)
    observed = {job.job_id: job.first_start_ms for job in engine.observe_jobs(sim)}
    assert {job.job_id: job.first_start_ms for job in expected} != observed
