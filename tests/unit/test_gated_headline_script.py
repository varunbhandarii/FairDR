"""The gated headline command on exported Toy 1 runs, read back from disk."""

import csv
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from tests.fixtures.toys import toy1
from tests.golden.test_gated_headline import _export, _slice

SCRIPT = Path(__file__).parents[2] / "scripts" / "analyze_gated_headline.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("analyze_gated_headline", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_command_writes_the_gated_tables(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    results, references = tmp_path / "results", tmp_path / "references"
    for seed in (0, 1):
        _export(results, toy1(), "throughput-greedy", "0", 19, seed=seed)
        _export(results, toy1(), "fairdr", "1", 19, seed=seed)
        _export(references, toy1(events=False), "throughput-greedy", "0", None, seed=seed)
    out = tmp_path / "out"
    _script().main(
        [
            str(results),
            "--references",
            str(references),
            "--data-root",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )
    assert "4 runs" in capsys.readouterr().out
    summary = (out / "summary.md").read_text(encoding="utf-8")
    # Both policies pause J3: x_B = 49/40 = 1.225 for each, and their M1 difference is 0.
    assert "| throughput-greedy | 2 | 0 | 1.2250 | 0.6125 |" in summary
    assert "| fairdr eta=1 | 2 | 0 | 1.2250 | 0.6125 |" in summary
    # Tied in both seeds: the ties rule reports the pair as identical and runs no test.
    assert "| fairdr eta=1 | 2 | 0.0000 | 0 / 0 / 2 | identical |" in summary
    # Fair-share slowdown of B in Toy 1 (toy instances): J3 27/40, J4 49/10, mean 223/80.
    with (out / "tenants.csv").open(encoding="utf-8", newline="") as stream:
        rows = {(row["run_id"][:4], row["tenant"]): row for row in csv.DictReader(stream)}
    assert {row["fair_share_slowdown"] for (_, tenant), row in rows.items() if tenant == "B"} == {
        "223/80"
    }
    with pytest.raises(SystemExit):
        _script().main(
            [str(references), "--data-root", str(tmp_path), "--out", str(tmp_path / "x")]
        )


def test_the_shaken_gate_warns_about_runs_exported_without_shakes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    results = tmp_path / "results"
    _export(results, toy1(), "throughput-greedy", "0", 0)
    _export(results, toy1(events=False), "throughput-greedy", "0", None)
    arguments = [str(results), "--data-root", str(tmp_path), "--out"]
    _script().main([*arguments, str(tmp_path / "shaken")])
    assert "1 runs were exported without shakes" in capsys.readouterr().err
    _script().main([*arguments, str(tmp_path / "floor"), "--gate", "floor"])
    assert capsys.readouterr().err == ""
    _script().main([*arguments, str(tmp_path / "dose"), "--gate", "dose"])
    assert "1 runs were exported without dose-matched placebos" in capsys.readouterr().err


def test_the_dose_gate_reads_exported_dose_placebos_and_reports_the_diagnostic(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    results = tmp_path / "results"
    for seed in (0, 1):
        _export(results, toy1(), "throughput-greedy", "0", 19, seed=seed, dose=19)
        _export(results, toy1(events=False), "throughput-greedy", "0", None, seed=seed)
    arguments = [str(results), "--data-root", str(tmp_path), "--out"]
    _script().main([*arguments, str(tmp_path / "dose"), "--gate", "dose"])
    assert capsys.readouterr().err == ""
    with (tmp_path / "dose" / "tests.csv").open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["tenant"] == "B"]
    # Toy 1 by hand: B's dose is 61.5 min and every dose placebo gives 29,520,000 GPU-ms.
    assert {
        (row["dose_hold_ms"], row["dose_count"], row["dose_floor_gpu_ms"], row["dose_gated_in"])
        for row in rows
    } == {("3690000", "19", "29520000", "false")}
    with (tmp_path / "dose" / "runs.csv").open(encoding="utf-8", newline="") as stream:
        runs = list(csv.DictReader(stream))
    assert {(r["gate"], r["dose_k"], r["harmed_pairs"], r["dose_gated_in"]) for r in runs} == {
        ("dose", "19", "1", "0")
    }
    summary = (tmp_path / "dose" / "summary.md").read_text(encoding="utf-8")
    # Under the dose gate B's indirect harm is gated out in both runs: x_B = 47/40.
    assert "| throughput-greedy | 2 | 0 | 1.1750 |" in summary
    assert "| 0 / 2 / 4 | 0 / 2 |" in summary
    # The shaken gate keeps it, and still reports the dose-matched diagnostic.
    _script().main([*arguments, str(tmp_path / "shaken")])
    summary = (tmp_path / "shaken" / "summary.md").read_text(encoding="utf-8")
    assert "| throughput-greedy | 2 | 0 | 1.2250 |" in summary
    assert "| 0 / 2 |" in summary
