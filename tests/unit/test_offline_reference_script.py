"""The instance script's dispatcher override, the history it then needs, and its roster."""

import importlib.util
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import get_args

import pytest

from fairdr.config import PolicyName, RunConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.offline.search import reference_observations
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
    _, fifo, _ = script.build(_base(), (), tmp_path, instance)
    assert fifo.dispatch == "fifo"
    history_path(tmp_path / "slice.csv").write_text(HISTORY, encoding="utf-8", newline="")
    _, inputs, _ = script.build(easy, (), tmp_path, instance)
    assert inputs.dispatch == "easy"
    assert [job.scheduler_estimate_ms for job in inputs.jobs] == [3_000_000, 500_000]


TWO_TENANTS = (
    "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state\n"
    "1,A,u,1000,4000000,8,1,false,COMPLETED\n"
    "2,B,v,1000,4000000,8,1,false,COMPLETED\n"
    "3,A,u,2000,600000,4,1,false,COMPLETED\n"
    "4,B,v,3000,600000,4,1,false,COMPLETED\n"
)
BASELINES = (
    "equal-cap",
    "random-victim",
    "themis-style",
    "horizon-planner",
    "horizon-planner-no-forecast",
    "hypp-no-memory",
    "hypp-daily-reset",
    "hypp-decayed",
)
REFERENCES = ("least-debt-first", "water-filling")


def test_the_roster_scores_every_configurable_policy_and_both_references(
    tmp_path: Path,
) -> None:
    script = _script()
    (tmp_path / "slice.csv").write_text(TWO_TENANTS, encoding="utf-8", newline="")
    base = RunConfig.model_validate(
        {
            "workload_path": "slice.csv",
            "topology": {
                "tenants": [
                    {"tenant": "A", "quota_gpus": 8, "node_ids": [0]},
                    {"tenant": "B", "quota_gpus": 8, "node_ids": [1]},
                ]
            },
            "power": {"drain_empty_nodes": False},
            "checkpoint": {"interval_ms": None},
            "policy": {"name": "throughput-greedy"},
            "horizon_ms": 40_000_000,
        }
    )
    # One event while both wide jobs run; the script recalibrates its target on the slice.
    event = CurtailmentEvent(1, 600_000, 1_200_000, 1_800_000, 0)
    config, inputs, draws = script.build(
        base, (event,), tmp_path, script.Instance("ab", ("A", "B"), 1)
    )
    assert list(draws) == [1]
    roster = script.policy_roster(config, inputs, draws)
    assert list(roster) == list(get_args(PolicyName.__value__))
    assert len(roster) == 17
    assert set(BASELINES) | set(REFERENCES) <= set(roster)
    assert all(roster[name].name == name for name in roster)
    rows = script.score_policies(config, inputs, reference_observations(inputs), None, draws)
    assert list(rows) == list(roster)
    for row in rows.values():
        assert set(row["global"]) == {"A", "B"}
        assert row["valid"]
        # The recalibrated target forces every policy to pause one of the wide jobs.
        assert any(Fraction(value) > 0 for value in row["global"].values())
