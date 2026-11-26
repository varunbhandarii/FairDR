"""The planted-hold oracle of the size and power script, on its saturated FIFO toy."""

import importlib.util
from fractions import Fraction
from pathlib import Path
from types import ModuleType

SCRIPT = Path(__file__).parents[2] / "scripts" / "attribution_power.py"


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("attribution_power", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_planted_holds_match_the_hand_values_and_the_floor_misses_half_a_second() -> None:
    rows = _script().toy_rows((500, 1_000, 60_000))
    assert [row["delta_ms"] for row in rows] == [500, 1_000, 60_000]
    for row in rows:
        # J1 and the three jobs queued behind it finish delta later: 4 jobs x 8 GPUs x delta.
        assert row["planted_indirect"] == 32 * row["delta_ms"]
        # The largest 1 s placebo holds J1: its three successors shift by 1 s, 3 x 8 x 1,000
        # GPU-ms, and the held job's own second is netted out.
        assert (row["floor"], row["placebos"]) == (24_000, 19)
        assert (row["shakes"], row["same_sign"], row["sign_p"]) == (19, 19, Fraction(1, 2**18))
        assert row["gated_shaken"] is True
    assert [row["gated_floor"] for row in rows] == [False, True, True]
