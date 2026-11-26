"""The validation report's dispatcher options: every EASY configuration it builds carries the
deferred-head rule, FIFO keeps the default, and the command line refuses ``reserved``
without EASY."""

import json
from pathlib import Path

import pytest

from fairdr.config import load_config
from scripts import validation_report as report

BASE = Path(__file__).parents[2] / "configs" / "base.yaml"


def test_easy_configurations_carry_the_deferred_backfill_rule() -> None:
    config = load_config(BASE)
    reserved = report.with_dispatch(config, "easy", "reserved")
    assert (reserved.engine.dispatch, reserved.engine.deferred_backfill) == ("easy", "reserved")
    assert report.with_dispatch(config, "easy").engine.deferred_backfill == "blocked"
    # Switching a reserved EASY scenario to FIFO restores the only rule FIFO accepts.
    fifo = report.with_dispatch(reserved, "fifo")
    assert (fifo.engine.dispatch, fifo.engine.deferred_backfill) == ("fifo", "blocked")


def test_sample_runs_use_the_rule(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sweep = tmp_path / "sweep.json"
    base = load_config(BASE).model_dump(mode="json")
    sweep.write_text(json.dumps({"base": base}), encoding="utf-8")
    monkeypatch.setattr(report, "SAMPLE", sweep)
    config = report.sample_config(3, "random-victim", {}, "easy", "reserved")
    assert (config.root_seed, config.policy.name) == (3, "random-victim")
    assert (config.engine.dispatch, config.engine.deferred_backfill) == ("easy", "reserved")
    default = report.sample_config(3, "random-victim", {})
    assert (default.engine.dispatch, default.engine.deferred_backfill) == ("fifo", "blocked")


def test_the_command_line_defaults_to_blocked_and_needs_easy_for_reserved(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert report.parse_args([]).deferred_backfill == "blocked"
    args = report.parse_args(["--dispatch", "easy", "--deferred-backfill", "reserved"])
    assert (args.dispatch, args.deferred_backfill) == ("easy", "reserved")
    with pytest.raises(SystemExit):
        report.parse_args(["--deferred-backfill", "reserved"])
    assert "needs --dispatch easy" in capsys.readouterr().err
    with pytest.raises(ValueError, match="needs dispatch 'easy'"):
        report.engine_settings("fifo", "reserved")
    with pytest.raises(ValueError, match="Unknown deferred backfill"):
        report.engine_settings("easy", "eager")
