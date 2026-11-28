"""The gated headline command on exported Toy 1 runs, read back from disk."""

import csv
import importlib.util
import json
from collections.abc import Callable
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fairdr.experiments import headline as module
from fairdr.experiments.headline import (
    RunHeadline,
    ShortJobShare,
    analyze_folder,
    analyze_runs,
    load_folder,
    short_job_share,
    summarize,
    without_job_maps,
    write_headline,
)
from fairdr.metrics import inference, stats
from tests.fixtures.toys import MINUTE_MS, toy1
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
    assert summary.startswith("# Ungated headline metrics (gate: none, tau: 10000 ms)\n")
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
    assert summaries[0]["paired_secondary"] == summaries[1]["paired_secondary"]
    assert (
        (shaken / "summary.md")
        .read_text(encoding="utf-8")
        .startswith("# Gated headline metrics (gate: shaken, tau: 10000 ms)\n")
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


# --- The slowdown floor tau and the short-job share of M1 ------------------------------------

F = Fraction


def test_tau_recomputes_the_slowdowns_and_the_short_job_share(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Toy 1 by hand under the gate none. J3 (180 min) and J4 (30 min) of B are each
    delayed 63 min and A is not delayed, so B is the worst tenant at every tau:

    - tau = 10 s, the configured floor: AS_3 = 63/180, AS_4 = 63/30 and x_B = 49/40; no job
      is shorter than tau, so the share is 0;
    - tau = 60 min: AS_4 = 63/60 = 21/20 and x_B = (7/20 + 21/20) / 2 = 7/10; J4 is short
      and contributes (21/20) / 2 = 21/40 of x_B, a share of 3/4;
    - tau = 180 min: AS_3 = AS_4 = 63/180 = 7/20 and x_B = 7/20; J3's R_j equals tau, so it
      is not short and J4 alone contributes 7/40, a share of 1/2.
    """
    results = _export_matrix(tmp_path, 0)
    arguments = [str(results), "--data-root", str(tmp_path), "--gate", "none", "--out"]
    cases = {
        None: ("10000", "49/40", "49/80", "0", "0"),
        60 * MINUTE_MS: ("3600000", "7/10", "7/20", "1", "3/4"),
        180 * MINUTE_MS: ("10800000", "7/20", "7/40", "1", "1/2"),
    }
    for tau, (shown, m1, m2, short, share) in cases.items():
        out = tmp_path / f"tau-{shown}"
        option = [] if tau is None else ["--tau-ms", str(tau)]
        _script().main([*arguments, str(out), *option])
        assert f"4 runs, gate none, tau {shown} ms" in capsys.readouterr().out
        assert {
            (
                row["tau_ms"],
                row["worst_tenant"],
                row["worst_exposed_jobs"],
                row["M1"],
                row["M1_short_jobs"],
                row["M1_short_share"],
                row["M2"],
            )
            for row in _rows(out / "runs.csv")
        } == {(shown, "B", "2", m1, short, share, m2)}
        tenants = _rows(out / "tenants.csv")
        assert {row["tau_ms"] for row in tenants} == {shown}
        assert {row["attributed_slowdown"] for row in tenants if row["tenant"] == "B"} == {m1}
        assert {row["tau_ms"] for row in _rows(out / "tests.csv")} == {shown}
        paired = _rows(out / "paired.csv")
        assert [(row["metric"], row["tenant"]) for row in paired] == [
            *((metric, "") for metric in ("M1", "M2", "M3", "M4", "M5", "M6", "Jain")),
            ("rho_u", "A"),
            ("rho_u", "B"),
            ("worst_rho", ""),
        ]
        assert {row["tau_ms"] for row in paired} == {shown}
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        assert summary["tau_ms"] == int(shown)
        assert summary["labels"]["throughput-greedy"]["mean_M1_short_share"] == _fraction(share)
        text = (out / "summary.md").read_text(encoding="utf-8")
        assert text.startswith(f"# Ungated headline metrics (gate: none, tau: {shown} ms)\n")
        assert f"| throughput-greedy | 2 | 0 | {float(Fraction(m1)):.4f} |" in text
        cells = f"{float(Fraction(share)):.4f} (2) | {short}.00 | 2.00 |"
        assert f"| throughput-greedy | {cells}" in text


def _fraction(text: str) -> str:
    """A fraction as summary.json spells it, always with a denominator."""
    value = Fraction(text)
    return f"{value.numerator}/{value.denominator}"


def test_tau_defaults_to_the_configured_floor_and_one_analysis_has_one(tmp_path: Path) -> None:
    results = _export_matrix(tmp_path, 0)
    hour = _set("configuration", "policy", "scoring", "slowdown_floor_ms", value=60 * MINUTE_MS)
    for seed in (0, 1):
        _amend(results, "fairdr", seed, hour)
    runs = load_folder(results)
    with pytest.raises(ValueError, match="configured with different slowdown floors"):
        analyze_runs(runs, runs, tmp_path, gate="none")
    # A tau chosen for the analysis settles it; each policy scored with its own floor.
    headlines = analyze_runs(runs, runs, tmp_path, gate="none", tau_ms=10_000)
    assert {headline.metrics.run.worst_slowdown for headline in headlines} == {Fraction(49, 40)}
    for seed in (0, 1):
        _amend(results, "throughput-greedy", seed, hour)
    runs = load_folder(results)
    headlines = analyze_runs(runs, runs, tmp_path, gate="none")
    assert {
        (headline.tau_ms, headline.metrics.run.worst_slowdown, headline.short.share)
        for headline in headlines
    } == {(60 * MINUTE_MS, Fraction(7, 10), Fraction(3, 4))}
    for tau in (0, -1, True):
        with pytest.raises(ValueError, match="positive whole number of ms"):
            analyze_runs(runs, runs, tmp_path, gate="none", tau_ms=tau)


# --- Folders analysed one run at a time -----------------------------------------------------

OUTPUTS = ("paired.csv", "runs.csv", "summary.json", "summary.md", "tenants.csv", "tests.csv")


def _export_references(tmp_path: Path) -> tuple[Path, Path]:
    """Toy 1 under two policies and two seeds, with two zero-event references per seed (one
    per policy, identical without events) in a folder of their own."""
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    results, references = tmp_path / "results", tmp_path / "references"
    for seed in (0, 1):
        _export(results, toy1(), "throughput-greedy", "0", 19, seed=seed, dose=19)
        _export(results, toy1(), "fairdr", "1", 19, seed=seed, dose=19)
        _export(references, toy1(events=False), "throughput-greedy", "0", None, seed=seed)
        _export(references, toy1(events=False), "fairdr", "1", None, seed=seed)
    return results, references


@pytest.mark.parametrize(
    ("gate", "tau_ms", "separate", "workers"),
    [
        ("shaken", None, False, 1),
        ("none", 60 * MINUTE_MS, False, 1),
        ("dose", None, True, 1),
        ("shaken", None, True, 2),
    ],
)
def test_the_folder_analysis_writes_the_in_memory_outputs_byte_for_byte(
    tmp_path: Path, gate: str, tau_ms: int | None, separate: bool, workers: int
) -> None:
    results, references = _export_references(tmp_path)
    if not separate:
        for folder in references.iterdir():
            folder.rename(results / folder.name)
    pool = references if separate else None
    runs = load_folder(results)
    loaded = load_folder(references) if separate else runs
    expected = analyze_runs(runs, loaded, tmp_path, gate=gate, tau_ms=tau_ms)
    found = analyze_folder(results, pool, tmp_path, gate=gate, tau_ms=tau_ms, workers=workers)
    # The same headlines in the same order, without the per-job maps no output reads.
    assert found == tuple(
        replace(item, metrics=without_job_maps(item.metrics)) for item in expected
    )
    assert all(not item.metrics.run.attributed_slowdown for item in found)
    write_headline(expected, tmp_path / "memory")
    write_headline(found, tmp_path / "folder")
    for name in OUTPUTS:
        memory = (tmp_path / "memory" / name).read_bytes()
        assert memory == (tmp_path / "folder" / name).read_bytes(), name


def test_each_reference_is_read_once_and_each_run_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    results, references = _export_references(tmp_path)
    observed: list[str] = []
    loaded: list[str] = []
    read_observations, read_run = module.load_observations, module.load_run

    def observations(path: Path) -> Any:
        observed.append(path.name)
        return read_observations(path)

    def run(path: Path) -> Any:
        loaded.append(path.name)
        return read_run(path)

    monkeypatch.setattr(module, "load_observations", observations)
    monkeypatch.setattr(module, "load_run", run)
    headlines = analyze_folder(results, references, tmp_path)
    # Each seed's two candidate references are compared once for both of its policies, and
    # only the curtailed runs are read in full.
    assert sorted(observed) == sorted(path.name for path in references.iterdir())
    assert sorted(loaded) == sorted(path.name for path in results.iterdir())
    assert [item.run_id for item in headlines] == sorted(item.run_id for item in headlines)


def test_the_folder_analysis_refuses_disagreeing_or_missing_references(tmp_path: Path) -> None:
    results, references = _export_references(tmp_path)
    folder = next(
        path
        for path in sorted(references.iterdir())
        if json.loads((path / "manifest.json").read_text())["configuration"]["root_seed"] == 1
    )
    rows = _rows(folder / "observations.csv")
    rows[0]["executed_ms"] = str(int(rows[0]["executed_ms"]) + 1)
    with (folder / "observations.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="zero-event references of seed 1 disagree"):
        analyze_runs(load_folder(results), load_folder(references), tmp_path)
    with pytest.raises(ValueError, match="zero-event references of seed 1 disagree"):
        analyze_folder(results, references, tmp_path)
    with pytest.raises(ValueError, match="no zero-event reference for seed"):
        analyze_folder(results, None, tmp_path)
    with pytest.raises(ValueError, match="number of workers"):
        analyze_folder(results, references, tmp_path, workers=0)


def test_the_command_gives_the_same_outputs_with_workers(tmp_path: Path) -> None:
    results, references = _export_references(tmp_path)
    arguments = [str(results), "--references", str(references), "--data-root", str(tmp_path)]
    _script().main([*arguments, "--out", str(tmp_path / "one")])
    _script().main([*arguments, "--out", str(tmp_path / "two"), "--workers", "2"])
    for name in OUTPUTS:
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()


@pytest.mark.parametrize("value", ["0", "-2", "1.5"])
def test_the_command_takes_workers_as_a_positive_whole_number(
    value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        _script().main([str(tmp_path), "--out", str(tmp_path / "out"), "--workers", value])
    assert raised.value.code == 2
    assert "argument --workers" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "ten"])
def test_the_command_takes_tau_as_a_positive_whole_number_of_ms(
    value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as raised:
        _script().main([str(tmp_path), "--out", str(tmp_path / "out"), "--tau-ms", value])
    assert raised.value.code == 2
    assert "argument --tau-ms" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_short_job_share_is_undefined_without_net_harm_to_the_worst_tenant(
    tmp_path: Path,
) -> None:
    runs = load_folder(_export_matrix(tmp_path, 0))
    tau = 60 * MINUTE_MS
    run = analyze_runs(runs, runs, tmp_path, gate="none", tau_ms=tau)[0].metrics.run
    assert short_job_share(toy1().jobs, run, tau) == ShortJobShare("B", 2, 1, Fraction(3, 4))
    # J3 gaining what J4 loses leaves x_B = 0, still above x_A = -1: no share to divide.
    offset = replace(
        run,
        attributed_slowdown={1: F(-1), 2: F(-1), 3: F(-21, 20), 4: F(21, 20)},
        tenant_slowdown={"A": F(-1), "B": F(0)},
        worst_tenant="B",
        worst_slowdown=F(0),
    )
    assert short_job_share(toy1().jobs, offset, tau) == ShortJobShare("B", 2, 1, None)


# --- Paired comparisons of the secondary metrics ---------------------------------------------

BASELINE = "throughput-greedy"
LABELS = ("fairdr eta=1", "fairdr eta=2")
SYNTHETIC: dict[str, dict[str, list[Any]]] = {
    "M1": {
        BASELINE: [F(3), F(5, 2), F(4), F(7, 2), F(5)],
        "fairdr eta=1": [F(2), F(5, 2), F(3), F(4), F(9, 2)],
        "fairdr eta=2": [F(1), F(2), F(3, 2), F(2), F(5, 2)],
    },
    "M2": {
        BASELINE: [F(1), F(1), F(2), F(2), F(3)],
        "fairdr eta=1": [F(3, 2), F(1), F(1), F(5, 2), F(2)],
        "fairdr eta=2": [F(1, 2), F(1, 4), F(1), F(3, 4), F(2)],
    },
    "M3": {
        BASELINE: [F(1, 2), F(2, 5), F(3, 5), F(1, 3), F(1, 4)],
        "fairdr eta=1": [F(1, 2)] * 5,
        "fairdr eta=2": [F(1, 10), F(1, 5), F(3, 10), F(1, 5), F(1, 10)],
    },
    "M4": {
        BASELINE: [F(10), F(12), F(9), F(11), F(14)],
        "fairdr eta=1": [F(9), F(13), F(9), F(10), F(12)],
        "fairdr eta=2": [F(5), None, F(6), F(4), F(7)],
    },
    # Useful GPU-ms: eta 1 matches the baseline in every seed (the ties rule).
    "M5": {
        BASELINE: [36_000_000, 72_000_000, 36_000_000, 54_000_000, 90_000_000],
        "fairdr eta=1": [36_000_000, 72_000_000, 36_000_000, 54_000_000, 90_000_000],
        "fairdr eta=2": [32_400_000, 72_000_000, 28_800_000, 52_200_000, 86_400_000],
    },
    "M6": {
        BASELINE: [F(1), F(2), F(1), F(3), F(2)],
        "fairdr eta=1": [F(1), F(3, 2), F(1), F(5, 2), F(2)],
        "fairdr eta=2": [F(2), F(3), F(5, 2), F(4), F(3)],
    },
    "Jain": {
        BASELINE: [F(1, 2), F(3, 5), F(2, 3), F(1, 2), F(3, 4)],
        "fairdr eta=1": [F(3, 5), F(3, 5), F(7, 10), F(2, 5), None],
        "fairdr eta=2": [F(4, 5), F(9, 10), F(3, 4), F(7, 10), F(4, 5)],
    },
    "worst_rho": {
        BASELINE: [F(4), F(5), F(6), F(5), F(7)],
        "fairdr eta=1": [F(4), F(5), F(6), F(5), F(7)],
        "fairdr eta=2": [F(3), F(4), F(4), F(6), F(5)],
    },
}
"""Per metric and label, one value per seed 0 to 4. M4 is undefined for eta 2 in seed 1 and
Jain for eta 1 in seed 4, which drops those seeds from those comparisons."""
RHO_U: dict[str, dict[str, list[Any]]] = {
    BASELINE: {"A": [F(1), F(3, 2), F(2), None, F(1)], "B": [F(5), F(4), F(6), F(5), F(7)]},
    "fairdr eta=1": {
        "A": [F(1), F(1), F(2), None, F(3, 2)],
        "B": [F(4), F(4), F(5), F(6), F(6)],
    },
    "fairdr eta=2": {
        "A": [F(1, 2), F(1), F(1), None, F(1)],
        "B": [F(3), F(3), F(4), F(4), F(5)],
    },
}
"""Per label and tenant, rho_u by seed; A has no exposed job in seed 3."""
FIELDS = {
    "M1": "worst_slowdown",
    "M2": "mean_slowdown",
    "M3": "gini",
    "M4": "p95_slowdown",
    "M5": "useful_gpu_ms",
    "M6": "wasted_gpu_hours",
    "Jain": "jain",
    "worst_rho": "worst_fair_share_slowdown",
}
TITLES = {
    "M2": "mean attributed slowdown",
    "M3": "corrected Gini of the clipped tenant slowdowns",
    "M4": "nearest-rank p95 per-job attributed slowdown",
    "M5": "useful work in GPU-hours",
    "M6": "wasted GPU-hours",
    "Jain": "Jain's index of the clipped tenant slowdowns",
    "worst_rho": "worst per-job fair-share slowdown",
}
SECONDARY = ("M2", "M3", "M4", "M5", "M6", "Jain", "rho_u", "worst_rho")
type Member = tuple[str, str | None]
"""A comparison's label and, for rho_u, its tenant."""


def _synthetic(headline: RunHeadline) -> RunHeadline:
    seed, name = headline.run.root_seed, headline.label
    values = {FIELDS[metric]: SYNTHETIC[metric][name][seed] for metric in FIELDS}
    rho = {tenant: RHO_U[name][tenant][seed] for tenant in ("A", "B")}
    run = replace(headline.metrics.run, **values, tenant_fair_share_slowdown=rho)
    return replace(headline, metrics=replace(headline.metrics, run=run))


def _paired_values(before: list[Any], after: list[Any], scale: int = 1) -> list[Fraction]:
    pairs = zip(before, after, strict=True)
    return [F(b - a, scale) for b, a in pairs if b is not None and a is not None]


def _diffs(metric: str) -> dict[Member, list[Fraction]]:
    """The baseline minus each label, seed by seed (in GPU-hours for M5), by member."""
    if metric == "rho_u":
        return {
            (label, tenant): _paired_values(RHO_U[BASELINE][tenant], RHO_U[label][tenant])
            for label in LABELS
            for tenant in ("A", "B")
        }
    scale = 3_600_000 if metric == "M5" else 1
    return {
        (label, None): _paired_values(SYNTHETIC[metric][BASELINE], SYNTHETIC[metric][label], scale)
        for label in LABELS
    }


def _comparison_id(metric: str, member: Member) -> str:
    label, tenant = member
    where = "" if tenant is None else f"{tenant}."
    return f"headline.{metric}.{where}{BASELINE}-{label.replace(' ', '_').replace('=', '_')}"


def _flat(metric: str, found: dict[str, Any]) -> dict[Member, inference.PairedComparison]:
    if metric == "rho_u":
        return {
            (label, tenant): row
            for label, by_tenant in found.items()
            for tenant, row in by_tenant.items()
        }
    return {(label, None): row for label, row in found.items()}


def _check_family(found: dict[Member, inference.PairedComparison], metric: str) -> None:
    """Each comparison against a direct computation with the stats and inference modules."""
    diffs = _diffs(metric)
    assert set(found) == set(diffs)
    tested = [member for member in diffs if any(diffs[member])]
    ids = {member: _comparison_id(metric, member) for member in diffs}
    p_values = {
        member: inference.sign_flip_test(diffs[member], comparison_id=ids[member]).p_value
        for member in tested
    }
    holm = inference.holm({ids[member]: p_values[member] for member in tested})
    level = F(1, 20) / max(1, len(tested))
    for member, values in diffs.items():
        row, key = found[member], ids[member]
        sign = stats.sign_test(values)
        assert row.comparison_id == key
        assert (row.n, row.estimate) == (len(values), stats.mean(values))
        assert (row.positive, row.negative, row.zeros) == (sign.positive, sign.negative, sign.ties)
        if member not in tested:
            assert row.identical and row.permutation is None and row.holm_p is None
            continue
        assert row.permutation is not None and row.wilcoxon is not None
        assert row.permutation.p_value == p_values[member]
        assert row.holm_p == holm[key]
        assert row.intervals == (
            inference.t_interval(values),
            inference.bca_interval(values, comparison_id=key),
            inference.bootstrap_t_interval(values, comparison_id=key),
        )
        # The tabulated t quantile of the stats module is rounded to three decimals.
        t, found_t = stats.student_t_interval(values), row.intervals[0]
        assert found_t.lower is not None and found_t.upper is not None
        assert found_t.lower + found_t.upper == pytest.approx(t.lower + t.upper, abs=1e-12)
        assert found_t.upper - found_t.lower == pytest.approx(t.upper - t.lower, rel=1e-3)
        adjusted = (
            inference.t_interval(values, alpha=level),
            inference.bca_interval(values, comparison_id=key, alpha=level, resamples=50_000),
            inference.bootstrap_t_interval(
                values, comparison_id=key, alpha=level, resamples=50_000
            ),
        )
        assert row.adjusted == (() if len(tested) == 1 else adjusted)
        assert row.wilcoxon == inference.wilcoxon_pratt(values)
        assert row.wilcoxon.hodges_lehmann == inference.hodges_lehmann(values)


def test_the_secondary_metrics_are_paired_as_m1_is_with_a_holm_family_each(
    tmp_path: Path,
) -> None:
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    results = tmp_path / "results"
    for seed in range(5):
        _export(results, toy1(), "throughput-greedy", "0", 0, seed=seed)
        _export(results, toy1(), "fairdr", "1", 0, seed=seed)
        _export(results, toy1(), "fairdr", "2", 0, seed=seed)
        _export(results, toy1(events=False), "throughput-greedy", "0", None, seed=seed)
    runs = load_folder(results)
    headlines = [_synthetic(item) for item in analyze_runs(runs, runs, tmp_path, gate="none")]
    summary = summarize(headlines)
    assert list(summary["paired_secondary"]) == list(SECONDARY)
    _check_family(_flat("M1", summary["paired_M1"]), "M1")
    for metric in SECONDARY:
        _check_family(_flat(metric, summary["paired_secondary"][metric]), metric)
    secondary = summary["paired_secondary"]
    # By hand: eta 2 wastes more GPU-hours and has a higher Jain index in all 5 seeds, so 2
    # of 32 sign patterns are as extreme; eta 1 ties the baseline on useful work and on the
    # worst rho_j in every seed and is not tested.
    for metric in ("M6", "Jain"):
        extreme = secondary[metric]["fairdr eta=2"].permutation
        assert extreme is not None and extreme.p_value == F(1, 16)
    assert secondary["M5"]["fairdr eta=1"].identical
    assert secondary["worst_rho"]["fairdr eta=1"].identical
    assert (secondary["M4"]["fairdr eta=2"].n, secondary["Jain"]["fairdr eta=1"].n) == (4, 4)
    # rho_u is one family of four tenant comparisons; A's seed 3 is undefined everywhere.
    assert {
        (label, tenant, row.n)
        for (label, tenant), row in _flat("rho_u", secondary["rho_u"]).items()
    } == {
        ("fairdr eta=1", "A", 4),
        ("fairdr eta=1", "B", 5),
        ("fairdr eta=2", "A", 4),
        ("fairdr eta=2", "B", 5),
    }
    assert summary["labels"][BASELINE]["mean_rho_u"] == {"A": F(11, 8), "B": F(27, 5)}

    out = tmp_path / "out"
    write_headline(headlines, out)
    rows = _rows(out / "paired.csv")
    assert [(row["metric"], row["family"], row["label"], row["tenant"]) for row in rows] == [
        (metric, "primary" if metric == "M1" else "secondary", label, tenant or "")
        for metric in ("M1", *SECONDARY)
        for label, tenant in _diffs(metric)
    ]
    for row in rows:
        metric, member = row["metric"], (row["label"], row["tenant"] or None)
        family = summary["paired_M1"] if metric == "M1" else secondary[metric]
        comparison = _flat(metric, family)[member]
        assert row["comparison_id"] == _comparison_id(metric, member)
        assert row["mean_difference"] == str(stats.mean(_diffs(metric)[member]))
        assert row["seeds"] == str(comparison.n)
        assert row["identical"] == str(comparison.identical).lower()
        assert row["holm_p"] == ("" if comparison.holm_p is None else str(comparison.holm_p))
        assert (row["gate"], row["tau_ms"], row["baseline"]) == ("none", "10000", BASELINE)
    text = (out / "summary.md").read_text(encoding="utf-8")
    assert "Paired M1, the primary family: throughput-greedy minus each policy" in text
    assert "Secondary metrics, reported for reading only: M1 is the primary family" in text
    for metric, title in TITLES.items():
        assert f"Paired {metric} ({title}), Holm within {metric}:" in text
    assert (
        "Paired rho_u (tenant fair-share slowdown), tenant by tenant, one Holm family over "
        "every policy and tenant:"
    ) in text
    for metric in SECONDARY:
        for (label, tenant), values in _diffs(metric).items():
            lead = label if tenant is None else f"{label} | {tenant}"
            assert f"| {lead} | {len(values)} | {float(stats.mean(values)):.4f} |" in text
    assert "| fairdr eta=1 | 5 | 0.0000 | 0 / 0 / 5 | identical |" in text


TABLES_SCRIPT = Path(__file__).parents[2] / "scripts" / "summarize_headline_tables.py"


def _tables_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("summarize_headline_tables", TABLES_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("placebos", "gate"), [(19, "shaken"), (0, "none")])
def test_the_summary_from_the_tables_is_the_analysis_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], placebos: int, gate: str
) -> None:
    results = _export_matrix(tmp_path, placebos)
    out = tmp_path / "out"
    _script().main([str(results), "--data-root", str(tmp_path), "--out", str(out), "--gate", gate])
    tables = tmp_path / "tables"
    tables.mkdir()
    for name in ("runs.csv", "tenants.csv", "tests.csv"):
        (tables / name).write_bytes((out / name).read_bytes())
    arguments = [str(tables), "--runs", str(results), "--references", str(results)]
    _tables_script().main([*arguments, "--baseline", "throughput-greedy"])
    assert "4 runs: wrote the summary" in capsys.readouterr().out
    for name in ("paired.csv", "summary.json", "summary.md"):
        assert (tables / name).read_bytes() == (out / name).read_bytes()
    # The summary is written once: a second run refuses before writing anything.
    with pytest.raises(SystemExit) as raised:
        _tables_script().main(arguments)
    assert raised.value.code == 2
    assert "already exists" in capsys.readouterr().err


def test_the_summary_from_the_tables_needs_every_manifest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results = _export_matrix(tmp_path, 0)
    out = tmp_path / "out"
    _script().main(
        [str(results), "--data-root", str(tmp_path), "--out", str(out), "--gate", "none"]
    )
    (out / "paired.csv").unlink()
    (out / "summary.json").unlink()
    (out / "summary.md").unlink()
    first = sorted(folder for folder in results.iterdir() if folder.is_dir())[0]
    with pytest.raises(SystemExit) as raised:
        _tables_script().main([str(out), "--runs", str(first), "--references", str(first)])
    assert raised.value.code == 2
    assert "Summary unavailable: " in capsys.readouterr().err
    assert not (out / "summary.json").exists()
