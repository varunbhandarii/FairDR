"""Power reconstruction from sufficient statistics, checked by hand on a small table."""

import numpy as np
import pytest

from fairdr.flexibility.trace import (
    ANCHORED_CURVES,
    BATCH,
    JOB_TYPES,
    KNOTS,
    PRIORITIES,
    SPOT,
    PodTable,
    RatioModel,
    ServerTable,
    UtilizationModel,
    central_models,
    curve_weights,
    draw_models,
    encode,
    prepare,
    rated_power_w,
    ratio_series,
    removable_by_class,
    utilization_series,
)
from fairdr.rng import DrawKey, generator

RATED = (400.0,)


def shares(gpu_hours: float, utilization: float) -> list[float]:
    return [gpu_hours * max(utilization - knot, 0.0) for knot in KNOTS[:4]]


def small_tables() -> tuple[PodTable, ServerTable]:
    # (hour, cluster, job type, priority, standby, w, null-util w, utilization, used cores)
    rows = [
        (0, 0, "training", "LP", False, 2.0, 0.0, 1.0, 2.0),
        (0, 0, "online_inference", "HP", False, 1.0, 0.0, 0.0, 0.0),
        (0, 1, "training", "HP", True, 1.0, 0.0, 0.0, 5.0),
        (0, 1, "offline_inference", "HP", False, 1.0, 1.0, 0.0, 0.0),
        (1, 0, "dev", "Other", False, 1.0, 0.0, 0.5, 0.0),
    ]
    pod = PodTable(
        clusters=("c0", "c1"),
        specs=("H20",),
        hour=np.array([r[0] for r in rows], dtype=np.int64),
        cluster=np.array([r[1] for r in rows], dtype=np.int64),
        spec=np.zeros(len(rows), dtype=np.int64),
        job_type=encode([r[2] for r in rows], JOB_TYPES),
        priority=encode([r[3] for r in rows], PRIORITIES),
        standby=np.array([r[4] for r in rows]),
        gpu_hours=np.array([r[5] for r in rows]),
        null_util_gpu_hours=np.array([r[6] for r in rows]),
        shares=np.array([shares(r[5] - r[6], r[7]) for r in rows]),
        cpu_used_cores=np.array([r[8] for r in rows]),
    )
    server = ServerTable(
        hour=np.array([0, 0, 1, 1], dtype=np.int64),
        cluster=np.array([0, 1, 0, 1], dtype=np.int64),
        spec=np.zeros(4, dtype=np.int64),
        gpu_count=np.array([4.0, 2.0, 4.0, 2.0]),
        cpu_cores=np.array([10.0, 4.0, 10.0, 4.0]),
    )
    return pod, server


def test_curve_weights_evaluate_the_piecewise_linear_curve_exactly() -> None:
    utilizations = np.array([0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0])
    gpu_hours = np.linspace(0.5, 2.0, utilizations.size)
    s = np.array([shares(w, u) for w, u in zip(gpu_hours, utilizations, strict=True)])
    for curve in ANCHORED_CURVES:
        expected = (gpu_hours * np.interp(utilizations, KNOTS, curve)).sum()
        assert (s @ curve_weights(curve)).sum() == pytest.approx(expected, rel=1e-12)


def test_curve_weights_reject_bad_curves() -> None:
    with pytest.raises(ValueError, match="starts at zero"):
        curve_weights((0.1, 0.2, 0.3, 0.4, 0.5))
    with pytest.raises(ValueError, match="one value per knot"):
        curve_weights((0.0, 1.0))


def test_encode_and_ratings() -> None:
    assert encode(["LP", "HP", "LP"], PRIORITIES).tolist() == [1, 0, 1]
    with pytest.raises(ValueError, match="Unknown label 'XX'"):
        encode(["XX"], PRIORITIES)
    assert rated_power_w("H800") == 700.0
    assert rated_power_w("XPU-C") == 475.0
    assert rated_power_w("B200") == 400.0


def test_utilization_model_matches_hand_calculation() -> None:
    pod, server = small_tables()
    prep = prepare(pod, server)
    series = utilization_series(prep, UtilizationModel(RATED))
    # Workload + unallocated idle (0.2 * 400 W per free GPU) + host (1.5 W per core, plus
    # 2.5 W per used core of non-standby pods).
    expected_it = np.array([[800 + 172 + 80 + 20, 240 + 240 + 15], [80 + 176 + 0 + 6, 160 + 6]])
    np.testing.assert_allclose(series.it_w, expected_it)
    np.testing.assert_allclose(series.relief_w[SPOT], [[640, 0], [0, 0]])
    np.testing.assert_allclose(series.relief_w[BATCH], [[640, 0], [96, 0]])
    np.testing.assert_allclose(series.fleet().it_w, [expected_it.sum(axis=0)])


def test_linear_family_and_no_online_floor() -> None:
    pod, server = small_tables()
    prep = prepare(pod, server)
    model = UtilizationModel(RATED, online_floor=None, anchored=False)
    series = utilization_series(prep, model)
    # Online inference at zero utilization now draws only its idle share.
    assert series.workload_w[0, 0] == pytest.approx(800 + 80)


def test_ratio_model_matches_hand_calculation() -> None:
    pod, server = small_tables()
    prep = prepare(pod, server)
    series = ratio_series(prep, RatioModel(RATED))
    host = 400 * 560 / 2400
    expected = [
        [640 + 320 + 40 + 4 * host, 320 + 3 * 40 + 4 * host],
        [80 + 320 + 2 * host, 2 * 40 + 2 * host],
    ]
    np.testing.assert_allclose(series.it_w, expected)
    np.testing.assert_allclose(series.relief_w[SPOT], [[560, 0], [0, 0]])
    np.testing.assert_allclose(series.relief_w[BATCH], [[560, 0], [280, 0]])


def test_hours_without_gpu_use_are_missing() -> None:
    pod, server = small_tables()
    server = ServerTable(
        hour=np.append(server.hour, 2),
        cluster=np.append(server.cluster, 0),
        spec=np.append(server.spec, 0),
        gpu_count=np.append(server.gpu_count, 4.0),
        cpu_cores=np.append(server.cpu_cores, 10.0),
    )
    prep = prepare(pod, server)
    assert prep.valid.tolist() == [True, True, False]
    series = ratio_series(prep, RatioModel(RATED))
    assert np.isnan(series.it_w[:, 2]).all()
    assert np.isnan(series.fleet().relief_w[SPOT][0, 2])


def test_removable_by_class_splits_spot_and_shift_layers() -> None:
    pod, server = small_tables()
    prep = prepare(pod, server)
    classes = removable_by_class(prep, UtilizationModel(RATED))
    np.testing.assert_allclose(classes[SPOT], [640, 0])
    np.testing.assert_allclose(classes["training"], [0, 0])
    np.testing.assert_allclose(classes["offline"], [96, 0])


def test_tables_validate_their_columns() -> None:
    pod, _ = small_tables()
    with pytest.raises(ValueError, match="one value per row"):
        PodTable(**{**_fields(pod), "gpu_hours": np.ones(2)})
    with pytest.raises(ValueError, match="finite and nonnegative"):
        PodTable(**{**_fields(pod), "gpu_hours": -np.ones(5)})
    with pytest.raises(ValueError, match="cluster codes"):
        PodTable(**{**_fields(pod), "cluster": np.full(5, 3, dtype=np.int64)})
    with pytest.raises(ValueError, match="Host peak"):
        UtilizationModel(RATED, host_idle_w_per_core=5.0, host_peak_w_per_core=4.0)
    with pytest.raises(ValueError, match="Bare idle"):
        RatioModel(RATED, bare_idle_fraction=0.9)


def _fields(pod: PodTable) -> dict:
    return {name: getattr(pod, name) for name in PodTable.__dataclass_fields__}


def test_draws_are_keyed_and_within_their_ranges() -> None:
    specs = ("A100", "H20", "XPU-A", "Z9")
    key = DrawKey(0, "flexibility.parameters", "replicate.3")
    first = draw_models(specs, generator(key))
    assert first == draw_models(specs, generator(key))
    utilization, ratio = first
    assert 300 <= utilization.rated_w[0] <= 460
    assert 340 <= utilization.rated_w[1] <= 460
    assert 250 <= utilization.rated_w[2] <= 700
    assert utilization.rated_w[3] == 400
    assert utilization.rated_w == ratio.rated_w
    assert 0.15 <= utilization.idle_fraction <= 0.25
    assert 0.70 <= ratio.active_fraction <= 0.87
    assert 560 / 2400 <= ratio.host_fraction_per_gpu <= 900 / 2400
    central_utilization, central_ratio = central_models(specs)
    assert central_utilization.rated_w == (400.0, 400.0, 475.0, 400.0)
    assert central_ratio.active_fraction == 0.8
