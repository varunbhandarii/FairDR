"""Dependable relief and feasible depth over event windows of an hourly series.

For an event of ``h`` hours starting at hour ``t``, with IT power ``P`` and removable power
``R``:

* the relief floor is ``min_{0 <= j < h} R[t + j]``; its ``(1 - alpha)`` quantile over start
  hours is the dependable relief ``K_{alpha,h}`` of Beyond Scalar Flexibility (Eq. 2);
* the feasible depth ``d*(t, h) = 1 - max_j (P[t + j] - R[t + j]) / P[t]`` is the deepest firm
  cap ``(1 - d) * P[t]``, fixed at the start as our events fix ``target_w``, that pausing all
  removable work would hold through the event, including growth of the remaining load;
* the window-mean feasible depth ``1 - max_j (P[t + j] - R[t + j]) / mean_j P[t + j]`` sets the
  cap from the mean load over the event window instead, the reference that the event
  specification names as a sensitivity.

A window touching a missing hour (NaN) is dropped, as in the paper.
"""

import math
from collections.abc import Collection, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _windows(values: FloatArray, hours: int) -> FloatArray:
    if type(hours) is not int or hours <= 0:
        raise ValueError("A window lasts a positive whole number of hours")
    if values.shape[-1] < hours:
        raise ValueError("The series is shorter than the window")
    return sliding_window_view(values, hours, axis=-1)


def window_min(values: FloatArray, hours: int) -> FloatArray:
    """Minimum over each window ``[t, t + hours)``; NaN if the window has a NaN."""
    return _windows(values, hours).min(axis=-1)


def window_max(values: FloatArray, hours: int) -> FloatArray:
    return _windows(values, hours).max(axis=-1)


def relief_floor(relief: FloatArray, hours: int) -> FloatArray:
    """Removable power held through each window (the paper's running minimum)."""
    return window_min(relief, hours)


def _divide(numerator: FloatArray, reference: FloatArray) -> FloatArray:
    usable = np.isfinite(reference) & (reference > 0) & np.isfinite(numerator)
    out = np.full(numerator.shape, np.nan)
    np.divide(numerator, reference, out=out, where=usable)
    return out


def _per_start(numerator: FloatArray, power: FloatArray, hours: int) -> FloatArray:
    return _divide(numerator, power[..., : power.shape[-1] - hours + 1])


def relief_share(power: FloatArray, relief: FloatArray, hours: int) -> FloatArray:
    """Relief floor as a share of IT power at the window start."""
    return _per_start(relief_floor(relief, hours), power, hours)


def feasible_depth(
    power: FloatArray, relief: FloatArray, hours: int, reference: str = "start"
) -> FloatArray:
    """``d*(t, hours)`` for every start; NaN where the window is incomplete.

    ``reference`` is ``"start"`` for a cap set from the load at the start (our events) or
    ``"mean"`` for a cap set from the mean load over the event window.
    """
    if power.shape != relief.shape:
        raise ValueError("Power and relief must align")
    remaining = window_max(power - relief, hours)
    if reference == "start":
        share = _per_start(remaining, power, hours)
    elif reference == "mean":
        share = _divide(remaining, _windows(power, hours).mean(axis=-1))
    else:
        raise ValueError("reference is 'start' or 'mean'")
    return 1.0 - share


def required_pause_share(
    power: FloatArray, relief: FloatArray, hours: int, depth: float
) -> FloatArray:
    """Share of removable power that must be paused to hold ``(1 - depth) * P[t]``:
    ``max_j (P[t + j] - (1 - depth) * P[t]) / R[t + j]``, at least zero; above one means the
    cap is not reachable by pausing alone, and NaN marks incomplete windows."""
    if not 0 <= depth < 1:
        raise ValueError("depth must lie in [0, 1)")
    windows_p = _windows(power, hours)
    windows_r = _windows(relief, hours)
    target = (1 - depth) * windows_p[..., :1]
    excess = windows_p - target
    with np.errstate(divide="ignore", invalid="ignore"):
        need = np.where(excess <= 0, 0.0, excess / windows_r)
    need = np.where(np.isfinite(windows_p).all(axis=-1, keepdims=True), need, np.nan)
    return np.max(need, axis=-1)


def finite(values: FloatArray) -> FloatArray:
    flat = np.asarray(values, dtype=np.float64).ravel()
    return flat[np.isfinite(flat)]


def lower_quantile(values: FloatArray, alpha: float) -> float:
    """The ``(1 - alpha)`` quantile of the finite values (linear interpolation, as
    ``numpy.quantile``): a level met in at least ``alpha`` of the windows."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    kept = finite(values)
    return float(np.quantile(kept, 1 - alpha)) if kept.size else math.nan


def empirical_cap(values: FloatArray, alpha: float) -> float:
    """The largest observed level covered in at least ``alpha`` of windows (the paper's
    facility-target rule, ``sort(x)[n - ceil(alpha * n)]``)."""
    kept = np.sort(finite(values))
    if not kept.size:
        return math.nan
    return float(kept[kept.size - math.ceil(alpha * kept.size)])


def exceedance(values: FloatArray, thresholds: Sequence[float]) -> list[float]:
    """Share of finite values at or above each threshold."""
    kept = finite(values)
    if not kept.size:
        return [math.nan for _ in thresholds]
    return [float(np.mean(kept >= threshold)) for threshold in thresholds]


def block_indices(n: int, block: int, gen: np.random.Generator) -> NDArray[np.intp]:
    """A moving-block bootstrap of ``range(n)``: blocks of ``block`` consecutive indices with
    uniform starts in ``[0, n - block]``, concatenated and cut to length ``n``."""
    if n <= 0 or not 0 < block <= n:
        raise ValueError("Require 0 < block <= n")
    count = math.ceil(n / block)
    starts = gen.integers(0, n - block + 1, size=count)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n].astype(np.intp)


def select_starts(
    values: FloatArray,
    index: NDArray[np.intp] | None = None,
    hours_of_day: Collection[int] | None = None,
) -> FloatArray:
    """Window values (last axis indexed by start hour) at the bootstrap positions that exist
    for this window length, kept only where the start's hour of day is allowed.

    Hour 0 of the series is midnight, so a start's hour of day is its index modulo 24.
    """
    n = values.shape[-1]
    positions = np.arange(n) if index is None else index[index < n]
    if hours_of_day is not None:
        if any(not 0 <= hour < 24 for hour in hours_of_day):
            raise ValueError("Hours of day lie in [0, 24)")
        positions = positions[np.isin(positions % 24, sorted(hours_of_day))]
    return values[..., positions]
