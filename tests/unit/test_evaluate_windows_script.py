"""The window evaluation command on an exported Toy 1 run: both re-synchronized shares and
the late-accrual share, pooled over runs."""

import csv
import importlib.util
from fractions import Fraction
from pathlib import Path
from types import ModuleType

import pytest

from fairdr.metrics.window import WindowOption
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
    # Late accrual over the final 6 h: all of A at 1 h and 3 h (the span starts before the
    # cut), 520 GPU-min at 6 h (the span [110, 470) min misses [49, 110)), none later.
    assert [
        (rows[name]["late_abs_gpu_ms"], rows[name]["late_net_gpu_ms"])
        for name in ("1 h", "3 h", "6 h", "12 h", "next notice")
    ] == [
        (str(504 * 60_000), str(504 * 60_000)),
        (str(1_008 * 60_000), str(1_008 * 60_000)),
        (str(520 * 60_000), str(520 * 60_000)),
        ("0", "0"),
        ("0", "0"),
    ]
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "| All runs | All runs, 1% | Re-synchronized pairs | 1% |" in summary
    assert "| next notice | 1.0000 | 1.0000 | 1.0000 | 2 / 2 | 2 / 2 |" in summary
    assert "## Late accrual" in summary
    assert "| All runs | All runs, net | Median run |" in summary
    assert "| 3 h | 1.0000 | 1.0000 | 1.0000 | 1.0000 |" in summary
    assert "| 6 h | 0.5159 | 0.5159 | 0.5159 | 0.5159 |" in summary
    assert "| next notice | 0.0000 | 0.0000 | 0.0000 | 0.0000 |" in summary
    assert "Chosen" not in summary


def test_combine_sums_the_late_accrual_rather_than_averaging_shares() -> None:
    combine = _script()._combine
    first = WindowOption(
        None,
        100,
        40,
        Fraction(2, 5),
        5,
        2,
        60,
        Fraction(3, 5),
        3,
        late_abs_gpu_ms=50,
        late_share=Fraction(1, 2),
        late_net_gpu_ms=50,
        late_net_share=Fraction(1, 2),
    )
    second = WindowOption(
        None,
        300,
        0,
        Fraction(0),
        5,
        0,
        0,
        Fraction(0),
        0,
        late_abs_gpu_ms=30,
        late_share=Fraction(1, 10),
        late_net_gpu_ms=-30,
        late_net_share=Fraction(1, 10),
    )
    empty = WindowOption(None, 0, 0, None, 5, 5, 0, None, 5)
    (pooled,) = combine([(first,), (second,), (empty,)])
    # Pooled over |A| = 400: |late| 80 gives 1/5, not the mean share 0.3; the signed net is
    # 50 - 30 = 20, so the net share is 1/20, not (50 + 30) / 400.
    assert pooled == WindowOption(
        None,
        400,
        40,
        Fraction(1, 10),
        15,
        7,
        60,
        Fraction(3, 20),
        8,
        late_abs_gpu_ms=80,
        late_share=Fraction(1, 5),
        late_net_gpu_ms=20,
        late_net_share=Fraction(1, 20),
    )
    assert combine([(empty,)])[0].late_share is None
