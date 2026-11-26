"""The instance script's dispatcher override and the scheduler history it then needs."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from fairdr.config import RunConfig
from fairdr.workload.estimates import history_path

SCRIPT = Path(__file__).parents[2] / "scripts" / "offline_reference.py"
SLICE = (
    "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
    "1,A,u,1000,4000000,8,1,false,COMPLETED\n"
    "2,A,u,2000,2000000,4,1,false,COMPLETED\n"
)
HISTORY = "job_id,elapsed_ms,user_history_ms\n1,0,3000000\n2,0,500000\n"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("offline_reference", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base() -> RunConfig:
    return RunConfig.model_validate(
        {
            "workload_path": "slice.csv",
            "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]},
            "power": {"drain_empty_nodes": False},
            "checkpoint": {"interval_ms": None},
            "horizon_ms": 40_000_000,
        }
    )


def test_the_flag_overrides_only_the_dispatcher() -> None:
    script = _script()
    base = _base()
    assert script.arguments().parse_args([]).dispatch is None
    assert script.arguments().parse_args(["--dispatch", "easy"]).dispatch == "easy"
    with pytest.raises(SystemExit):
        script.arguments().parse_args(["--dispatch", "sjf"])
    assert script.with_dispatch(base, None) is base
    easy = script.with_dispatch(base, "easy")
    assert easy.engine.dispatch == "easy"
    assert easy.model_dump(exclude={"engine"}) == base.model_dump(exclude={"engine"})


def test_easy_instances_read_the_scheduler_history(tmp_path: Path) -> None:
    script = _script()
    (tmp_path / "slice.csv").write_text(SLICE, encoding="utf-8", newline="")
    instance = script.Instance("a", ("A",), 1)
    easy = script.with_dispatch(_base(), "easy")
    with pytest.raises(ValueError, match="scheduler history"):
        script.build(easy, (), tmp_path, instance)
    _, fifo = script.build(_base(), (), tmp_path, instance)
    assert fifo.dispatch == "fifo"
    history_path(tmp_path / "slice.csv").write_text(HISTORY, encoding="utf-8", newline="")
    _, inputs = script.build(easy, (), tmp_path, instance)
    assert inputs.dispatch == "easy"
    assert [job.scheduler_estimate_ms for job in inputs.jobs] == [3_000_000, 500_000]
