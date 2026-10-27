import importlib.util
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "make_figures.py"
TENANTS = (
    "seed,policy,tenant,x,direct_per_quota_ms,attributed_gpu_per_quota_ms,direct_share,"
    "leave_out_ratio,exposure_jobs,exposure_gpu_hours,direct_by_event\n"
    'GREEDY0A,0/1,0/1,0/1,,,2,1/1,"{""1"":""0/1""}"\n'
    'GREEDY0B,49/40,7380000/1,7560000/1,41/42,,2,1/1,"{""1"":""7380000/1""}"\n'
    'GREEDY1A,0/1,0/1,0/1,,,2,1/1,"{""1"":""0/1"",""2"":""60000/1""}"\n'
    'GREEDY1B,1/1,3600000/1,7560000/1,,,2,1/1,"{""1"":""3600000/1""}"\n'
    'FAIR0A,1/2,0/1,0/1,,,2,1/1,"{""1"":""0/1""}"\n'
    'FAIR0B,1/2,0/1,0/1,,,2,1/1,"{""1"":""0/1""}"\n'
)


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _analysis(tmp_path: Path) -> Path:
    text = (
        TENANTS.replace("GREEDY0A", "0,throughput-greedy,A")
        .replace("GREEDY0B", "0,throughput-greedy,B")
        .replace("GREEDY1A", "1,throughput-greedy,A")
        .replace("GREEDY1B", "1,throughput-greedy,B")
        .replace("FAIR0A", "0,fairdr,A")
        .replace("FAIR0B", "0,fairdr,B")
    )
    folder = tmp_path / "analysis"
    folder.mkdir(parents=True)
    (folder / "tenants.csv").write_text(text, encoding="utf-8", newline="")
    return folder


def test_series_and_event_means(tmp_path: Path) -> None:
    script = _script()
    rows = script.read_tenants(_analysis(tmp_path) / "tenants.csv")
    assert script.slowdown_series(rows) == {
        "fairdr": {"A": [Fraction(1, 2)], "B": [Fraction(1, 2)]},
        "throughput-greedy": {"A": [0, 0], "B": [Fraction(49, 40), 1]},
    }
    burden = script.event_burden(rows)
    assert burden["throughput-greedy"] == {
        1: {"A": 0, "B": Fraction(7_380_000 + 3_600_000, 2)},
        2: {"A": 30_000, "B": 0},
    }
    assert burden["fairdr"] == {1: {"A": 0, "B": 0}}


def test_figures_are_written_once(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    script = _script()
    out = tmp_path / "figures"
    written = script.make_figures(_analysis(tmp_path), out)
    assert sorted(path.name for path in written) == [
        "event_burden.pdf",
        "event_burden.png",
        "tenant_slowdown.pdf",
        "tenant_slowdown.png",
    ]
    assert all(path.stat().st_size > 0 for path in written)
    with pytest.raises(FileExistsError):
        script.make_figures(_analysis(tmp_path / "again"), out)
