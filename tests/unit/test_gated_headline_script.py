"""The gated headline command on exported Toy 1 runs, read back from disk."""

import csv
import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fairdr.experiments.headline import analyze_runs, load_folder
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


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _export_matrix(tmp_path: Path, placebos: int) -> Path:
    """Toy 1 under two policies and two seeds, with their zero-event references."""
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    results = tmp_path / "results"
    for seed in (0, 1):
        _export(results, toy1(), "throughput-greedy", "0", placebos, seed=seed)
        _export(results, toy1(), "fairdr", "1", placebos, seed=seed)
        _export(results, toy1(events=False), "throughput-greedy", "0", None, seed=seed)
    return results


def test_runs_without_shakes_or_placebos_take_the_gate_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _export_matrix(tmp_path, 0)
    arguments = [str(results), "--data-root", str(tmp_path), "--out"]
    # Every testing gate refuses them instead of gating all their indirect harm out.
    for gate, branches in (
        ("shaken", "shakes"),
        ("floor", "placebos"),
        ("dose", "dose-matched placebos"),
    ):
        with pytest.raises(SystemExit) as raised:
            _script().main([*arguments, str(tmp_path / gate), "--gate", gate])
        assert raised.value.code == 2
        error = capsys.readouterr().err
        assert "4 runs (first " in error
        assert f"exported without {branches}, so the {gate} gate" in error
        assert not (tmp_path / gate).exists()
    with pytest.raises(SystemExit):
        _script().main([*arguments, str(tmp_path / "default")])
    assert "were exported without shakes, so the shaken gate" in capsys.readouterr().err

    out = tmp_path / "none"
    _script().main([*arguments, str(out), "--gate", "none"])
    assert "4 runs, gate none" in capsys.readouterr().out
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert summary.startswith("# Ungated headline metrics (gate: none)\n")
    # Toy 1 by hand: with G = 1, J4 keeps its 3 min of indirect harm, so x_B = 49/40 under
    # both policies; each run's two pairs are gated in untested, and B's is harmed.
    assert "| throughput-greedy | 2 | 0 | 1.2250 | 0.6125 |" in summary
    assert "| fairdr eta=1 | 2 | 0 | 1.2250 | 0.6125 |" in summary
    assert "| 4 / 0 / 4 | 0 / 2 |" in summary
    runs = _rows(out / "runs.csv")
    assert {
        (row["gate"], row["shake_k"], row["placebo_k"], row["gated_in"], row["gated_out_share"])
        for row in runs
    } == {("none", "0", "0", "2", "0")}
    assert {row["gate"] for row in _rows(out / "tenants.csv")} == {"none"}
    assert json.loads((out / "summary.json").read_text(encoding="utf-8"))["gate"] == "none"


METRIC_COLUMNS = (
    "M1",
    "M2",
    "M3_gini",
    "M3_clipped",
    "jain",
    "jain_total",
    "M4_p95",
    "M4_affected_share",
    "M4_p95_affected",
    "M5_useful_gpu_h",
    "M5_ratio",
    "M6_wasted_gpu_h",
    "gq_jain",
    "gated_out_share",
)


def test_the_gate_none_matches_the_shaken_gate_when_that_gates_every_pair_in(
    tmp_path: Path,
) -> None:
    results = _export_matrix(tmp_path, 19)
    arguments = [str(results), "--data-root", str(tmp_path), "--out"]
    _script().main([*arguments, str(tmp_path / "shaken")])
    _script().main([*arguments, str(tmp_path / "none"), "--gate", "none"])
    shaken, none = tmp_path / "shaken", tmp_path / "none"
    # The shaken gate gates in every pair with indirect harm (B's, 13 of 13 shakes).
    harmed = [row for row in _rows(shaken / "tests.csv") if row["indirect_gpu_ms"] != "0"]
    assert len(harmed) == 4
    assert {row["shaken_gated_in"] for row in harmed} == {"true"}
    # So both gates give the same headline, run by run and tenant by tenant.
    shaken_runs, none_runs = _rows(shaken / "runs.csv"), _rows(none / "runs.csv")
    assert [row["gate"] for row in shaken_runs] == ["shaken"] * 4
    assert [row["gate"] for row in none_runs] == ["none"] * 4
    assert [[row[name] for name in METRIC_COLUMNS] for row in shaken_runs] == [
        [row[name] for name in METRIC_COLUMNS] for row in none_runs
    ]
    shaken_tenants, none_tenants = _rows(shaken / "tenants.csv"), _rows(none / "tenants.csv")
    assert [{**row, "gate": ""} for row in shaken_tenants] == [
        {**row, "gate": ""} for row in none_tenants
    ]
    summaries = [
        json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        for folder in (shaken, none)
    ]
    assert [summary["gate"] for summary in summaries] == ["shaken", "none"]
    for name in ("mean_M1", "mean_M2", "mean_jain", "mean_x"):
        assert {label: row[name] for label, row in summaries[0]["labels"].items()} == {
            label: row[name] for label, row in summaries[1]["labels"].items()
        }
    assert summaries[0]["paired_M1"] == summaries[1]["paired_M1"]
    assert (
        (shaken / "summary.md")
        .read_text(encoding="utf-8")
        .startswith("# Gated headline metrics (gate: shaken)\n")
    )


def _amend(results: Path, policy: str, seed: int, change: Callable[[dict[str, Any]], None]) -> None:
    """Edit the stored manifest of one curtailed run, as if it had been made that way."""
    for folder in results.iterdir():
        path = folder / "manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        configuration = manifest["configuration"]
        if (
            configuration["policy"]["name"] == policy
            and configuration["root_seed"] == seed
            and configuration["events"]
        ):
            change(manifest)
            path.write_text(json.dumps(manifest), encoding="utf-8")
            return
    raise AssertionError(f"no {policy} run of seed {seed}")


def _set(*path: str, value: object) -> Callable[[dict[str, Any]], None]:
    def change(manifest: dict[str, Any]) -> None:
        document = manifest
        for key in path[:-1]:
            document = document.setdefault(key, {})
        document[path[-1]] = value

    return change


@pytest.mark.parametrize(
    ("change", "seeds", "message"),
    [
        # A label whose seeds come from two prediction scenarios would be pooled silently.
        (
            _set("configuration", "workload", "prediction_error", value="0.25"),
            (1,),
            "Runs differ in workload.prediction_error",
        ),
        (
            _set("configuration", "workload", "arrival_shake", value=True),
            (0, 1),
            "Runs differ in workload.arrival_shake",
        ),
        (
            _set(
                "configuration",
                "engine",
                value={"dispatch": "easy", "deferred_backfill": "reserved"},
            ),
            (0, 1),
            "engine.deferred_backfill (blocked in",
        ),
        (
            _set("configuration", "attribution", "window_ms", value=3_600_000),
            (0,),
            "Runs differ in attribution.window_ms",
        ),
        (
            _set("attribution", "window_ms", value=3_600_000),
            (1,),
            "Runs differ in export.window_ms",
        ),
        (_set("attribution", "shake_k", value=10), (1,), "Runs differ in export.shake_k"),
        (
            _set("configuration", "policy", "admission_aware", value=True),
            (1,),
            "Label 'fairdr eta=1' covers runs with different policy settings: "
            "policy.admission_aware",
        ),
    ],
)
def test_runs_of_another_experiment_are_refused_not_pooled(
    tmp_path: Path,
    change: Callable[[dict[str, Any]], None],
    seeds: tuple[int, ...],
    message: str,
) -> None:
    results = _export_matrix(tmp_path, 19)
    for seed in seeds:
        _amend(results, "fairdr", seed, change)
    runs = load_folder(results)
    with pytest.raises(ValueError, match="analyse each experiment from its own folder") as raised:
        analyze_runs(runs, runs, tmp_path)
    assert message in str(raised.value)


def test_runs_with_other_event_targets_or_times_are_refused(tmp_path: Path) -> None:
    results = _export_matrix(tmp_path, 19)

    def deeper(manifest: dict[str, Any]) -> None:
        manifest["configuration"]["events"][0]["target_w"] -= 1

    _amend(results, "fairdr", 0, deeper)
    runs = load_folder(results)
    with pytest.raises(ValueError, match="Runs of seed 0 have different event targets"):
        analyze_runs(runs, runs, tmp_path)
    _amend(results, "throughput-greedy", 0, deeper)

    def later(manifest: dict[str, Any]) -> None:
        manifest["configuration"]["events"][0]["end_ms"] += 60_000

    for policy in ("throughput-greedy", "fairdr"):
        _amend(results, policy, 1, later)
    runs = load_folder(results)
    with pytest.raises(ValueError, match="Runs have different event times"):
        analyze_runs(runs, runs, tmp_path)


def test_settings_without_effect_do_not_split_an_experiment(tmp_path: Path) -> None:
    results = _export_matrix(tmp_path, 19)
    # FIFO dispatch never reads the estimate rule, and the defaults may be spelled out.
    _amend(
        results, "fairdr", 0, _set("configuration", "workload", "scheduler_estimate", value="limit")
    )
    _amend(results, "fairdr", 1, _set("configuration", "workload", "arrival_shake", value=False))
    runs = load_folder(results)
    assert len(analyze_runs(runs, runs, tmp_path, gate="none")) == 4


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
