"""The study's table-merging, lambda-selection, comparison and digest-check scripts."""

import csv
import importlib.util
import io
import json
import tarfile
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

SCRIPTS = Path(__file__).parents[2] / "scripts"


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


RUNS = ["run_id", "label", "root_seed", "M1"]
TENANTS = ["run_id", "tenant", "x"]
TESTS = ["run_id", "event", "p"]


def _part(folder: Path, runs: list[tuple[str, str, int]]) -> None:
    _write(folder / "runs.csv", RUNS, [[r, label, seed, 1] for r, label, seed in runs])
    _write(folder / "tenants.csv", TENANTS, [[r, t, 0] for r, _, _ in runs for t in ("b", "a")])
    _write(folder / "tests.csv", TESTS, [[r, 1, 0] for r, _, _ in runs])


def test_merged_parts_list_runs_in_identity_order_with_their_rows_together(tmp_path: Path) -> None:
    merge = _script("merge_part_tables")
    _part(tmp_path / "p1", [("c", "x", 2), ("a", "x", 0)])
    _part(tmp_path / "p2", [("b", "x", 1)])
    counts = merge.merge(tmp_path / "out", [tmp_path / "p1", tmp_path / "p2"])
    assert counts == {"runs.csv": 3, "tenants.csv": 6, "tests.csv": 3}
    lines = (tmp_path / "out" / "runs.csv").read_text(encoding="utf-8").splitlines()
    assert [line.split(",")[0] for line in lines[1:]] == ["a", "b", "c"]
    tenants = (tmp_path / "out" / "tenants.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert [line.split(",")[:2] for line in tenants[:2]] == [["a", "b"], ["a", "a"]]


@pytest.mark.parametrize(
    ("second", "message"),
    [([("a", "x", 5)], "more than one part"), ([("z", "x", 0)], "label and seed")],
)
def test_merging_refuses_a_run_twice_and_one_configuration_twice(
    tmp_path: Path, second: list[tuple[str, str, int]], message: str
) -> None:
    merge = _script("merge_part_tables")
    _part(tmp_path / "p1", [("a", "x", 0)])
    _part(tmp_path / "p2", second)
    with pytest.raises(ValueError, match=message):
        merge.merge(tmp_path / "out", [tmp_path / "p1", tmp_path / "p2"])
    assert not (tmp_path / "out").exists()


def _cell(module: ModuleType, eta: str, lam: str, m1: str, m6: str, se: float) -> object:
    return module.Cell(eta, lam, Fraction(m1), Fraction(m6), se)


def test_the_lambda_rule_takes_the_largest_lambda_within_one_se_of_the_best() -> None:
    select = _script("select_lambda")
    cells = [
        _cell(select, "1", "0.000001", "430", "13.8", 20.0),  # admissible, far from the best
        _cell(select, "1", "0.0000001", "300", "14.5", 15.0),  # best admissible
        _cell(select, "2", "0.0000003", "310", "14.7", 18.0),  # within one SE, larger lambda
        _cell(select, "4", "0.0000003", "305", "14.6", 18.0),  # same lambda, larger eta
        _cell(select, "1", "0", "100", "21.0", 10.0),  # lowest M1 but over the waste bound
    ]
    chosen, best, limit = select.choose(cells, Fraction("14.78"))
    assert (best.eta, best.lam) == ("1", "0.0000001")
    assert limit == pytest.approx(315.0)
    assert (chosen.eta, chosen.lam) == ("2", "0.0000003")


def test_the_lambda_rule_keeps_the_default_when_it_is_within_one_se() -> None:
    select = _script("select_lambda")
    cells = [
        _cell(select, "1", "0.000001", "434.8", "13.83", 22.2),
        _cell(select, "2", "0.0000001", "420", "14.7", 20.0),
    ]
    chosen, _, _ = select.choose(cells, Fraction("14.78"))
    assert (chosen.eta, chosen.lam) == select.DEFAULT


SECONDARY_RUNS = ["run_id", "label", "root_seed", "valid", "gate", "window_ms", "M1", "M2",
                  "M6_wasted_gpu_h", "worst_tenant"]  # fmt: skip


def test_comparisons_pair_folders_by_seed_and_skip_missing_folders(tmp_path: Path) -> None:
    secondary = _script("secondary_comparisons")
    tables = tmp_path / "tables"
    arms = ("fairdr eta=1", "throughput-greedy", "per-event-proportional", "hypp-cumulative-watts")
    anchor = [
        [f"{arm}-{seed}", arm, seed, "true", "none", "", 100 + seed + 10 * i, 10, 1, "a"]
        for seed in range(20, 26)
        for i, arm in enumerate(arms)
    ]
    _write(tables / "A-ungated" / "runs.csv", SECONDARY_RUNS, anchor)
    lam = [
        ["e-" + str(s), arm, s, "true", "none", "", 50 + s, 5, 2, "a"]
        for s in range(20, 26)
        for arm in ("fairdr eta=1", "throughput-greedy")
    ]
    _write(tables / "E-lambda0" / "runs.csv", SECONDARY_RUNS, lam)
    secondary.main([str(tables), str(tmp_path / "out"), "--workers", "1"])
    with (tmp_path / "out" / "pairs.csv").open(newline="", encoding="utf-8") as stream:
        pairs = [r for r in csv.DictReader(stream) if r["family"] == "E.lambda0-minus-anchor"]
    m1 = {r["comparison"]: r for r in pairs if r["metric"] == "M1"}
    assert float(m1["fairdr_eta_1"]["mean_diff"]) == pytest.approx(-50.0)
    assert float(m1["throughput-greedy"]["mean_diff"]) == pytest.approx(-60.0)
    assert m1["fairdr_eta_1"]["n"] == "6"
    missing = (tmp_path / "out" / "missing.txt").read_text(encoding="utf-8")
    assert "family A2 M1: A2" in missing


def _archive(path: Path, runs: list[tuple[str, int, str]]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for folder, seed, digest in runs:
            manifest = {
                "configuration": {"root_seed": seed, "policy": {"name": "fairdr"}},
                "final_digest": digest,
            }
            data = json.dumps(manifest).encode()
            info = tarfile.TarInfo(f"runs/{folder}/manifest.json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_digest_check_matches_configurations_across_run_identities(tmp_path: Path) -> None:
    check = _script("check_digests")
    _archive(tmp_path / "a.tar.gz", [("id1", 1, "d1"), ("id2", 2, "d2")])
    _archive(tmp_path / "b.tar.gz", [("other1", 1, "d1"), ("other2", 2, "d2"), ("x", 3, "d3")])
    check.main([str(tmp_path / "a.tar.gz"), str(tmp_path / "b.tar.gz")])
    _archive(tmp_path / "c.tar.gz", [("id9", 2, "changed")])
    with pytest.raises(SystemExit, match="seeds \\[2\\]"):
        check.main([str(tmp_path / "a.tar.gz"), str(tmp_path / "c.tar.gz")])
