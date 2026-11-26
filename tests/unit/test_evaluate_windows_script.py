"""The window evaluation command on an exported Toy 1 run: both re-synchronized shares."""

import csv
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from tests.fixtures.toys import toy1
from tests.golden.test_gated_headline import _export, _slice

SCRIPT = Path(__file__).parents[2] / "scripts" / "evaluate_windows.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("evaluate_windows", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_command_reports_exact_and_tolerant_shares(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "slice.csv").write_bytes(_slice(toy1()))
    _export(tmp_path / "results", toy1(), "throughput-greedy", "0", 0)
    out = tmp_path / "out"
    _script().main([str(tmp_path / "results"), "--data-root", str(tmp_path), "--out", str(out)])
    assert "Wrote" in capsys.readouterr().out
    with (out / "windows.csv").open(encoding="utf-8", newline="") as stream:
        rows = {row["window"]: row for row in csv.DictReader(stream)}
    # Toy 1 by hand: B's queues agree from 243 min, so only windows ending at 303 min or
    # later are re-synchronized; B's |A| is 1,008 GPU-min once J4 is 63 min late.
    assert [rows[name]["resynchronized_pairs"] for name in ("1 h", "3 h", "6 h", "12 h")] == [
        "1",
        "1",
        "2",
        "2",
    ]
    final = rows["next notice"]
    assert (final["abs_attributed_gpu_ms"], final["resynchronized_abs_gpu_ms"]) == (
        str(1_008 * 60_000),
        str(1_008 * 60_000),
    )
    assert (
        final["tolerant_resynchronized_pairs"],
        final["tolerant_resynchronized_abs_gpu_ms"],
    ) == (
        "2",
        str(1_008 * 60_000),
    )
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| All runs | All runs, 1% | Re-synchronized pairs | 1% |" in summary
    assert "| next notice | 1.0000 | 1.0000 | 1.0000 | 2 / 2 | 2 / 2 |" in summary
    assert "Chosen" not in summary
