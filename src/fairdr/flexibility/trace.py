"""Hourly IT power and removable power per cluster from the trace's sufficient statistics.

Each pod-table row aggregates the pods of one (hour, cluster, GPU model, job type, priority,
state) cell of cluster-trace-gpu-v2026: used GPU-hours ``w``, the GPU-hours without a
utilization sample, and ``S_b = sum(w * max(u - b, 0))`` for b in 0, 0.25, 0.5 and 0.75. A curve
``g`` that is piecewise linear on the knots 0, 0.25, 0.5, 0.75, 1 with ``g(0) = 0`` satisfies
``sum(w * g(u)) = sum_b c_b * S_b`` exactly, so every power model below is evaluated without
the raw 351 GB table. Powers are hourly means in watts (one GPU-hour per hour is one GPU).

Two models are provided:

* ``UtilizationModel`` reproduces Beyond Scalar Flexibility (Li, arXiv 2609.05406;
  ``src/powermodel.py`` and ``configs/power_curves.yaml`` at release v1.1.0). Removable power
  is the active term of the eligible pods; the reclaimed GPU keeps its allocated idle draw.
* ``RatioModel`` applies our V100 power sheet as fractions of each GPU's rated power: active
  240 W, allocated idle 60 W and bare idle 30 W of a 300 W GPU, and a 560 W host per eight
  GPUs. A paused job releases its GPUs to bare idle, as in the simulator.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

JOB_TYPES = ("training", "online_inference", "offline_inference", "dev", "other", "unknown")
PRIORITIES = ("HP", "LP", "Other")
KNOTS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRAINING, ONLINE, OFFLINE = 0, 1, 2
HP, LP = 0, 1

# Fractions of the idle-to-rated span at the knots; anything not named uses the default.
ANCHORED_CURVES = (
    (0.0, 0.50, 0.75, 0.90, 1.00),  # training
    (0.0, 0.20, 0.35, 0.45, 0.55),  # online inference
    (0.0, 0.30, 0.50, 0.70, 0.85),  # offline inference
    (0.0, 0.25, 0.50, 0.75, 1.00),  # default
)
LINEAR_CURVE = (0.0, 0.25, 0.50, 0.75, 1.00)

# Rated power in watts (Beyond Scalar Flexibility, configs/power_curves.yaml).
RATED_W = {
    "A10": 150.0,
    "A30": 165.0,
    "A100": 400.0,
    "A800": 400.0,
    "H800": 700.0,
    "H20": 400.0,
    "H20-141GB": 400.0,
    "L20": 275.0,
}
RATED_RANGE_W = {"A100": (300.0, 460.0), "A800": (300.0, 460.0)}
XPU_RANGE_W = (250.0, 700.0)
DEFAULT_RATED_W = 400.0
RATED_RELATIVE_UNCERTAINTY = 0.15

SPOT = "spot"
BATCH = "batch"
ELIGIBILITY = (SPOT, BATCH)


@dataclass(frozen=True, slots=True)
class PodTable:
    """Rows of the pod sufficient-statistics table, with categorical columns as codes.

    ``hour`` is ``day * 24 + hour``; ``cluster`` and ``spec`` index ``clusters`` and ``specs``;
    ``job_type`` and ``priority`` index ``JOB_TYPES`` and ``PRIORITIES``; ``shares`` holds
    S_0, S_25, S_50 and S_75 in its four columns.
    """

    clusters: tuple[str, ...]
    specs: tuple[str, ...]
    hour: NDArray[np.int64]
    cluster: NDArray[np.int64]
    spec: NDArray[np.int64]
    job_type: NDArray[np.int64]
    priority: NDArray[np.int64]
    standby: NDArray[np.bool_]
    gpu_hours: NDArray[np.float64]
    null_util_gpu_hours: NDArray[np.float64]
    shares: NDArray[np.float64]
    cpu_used_cores: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = self.hour.shape[0]
        columns = (
            self.cluster,
            self.spec,
            self.job_type,
            self.priority,
            self.standby,
            self.gpu_hours,
            self.null_util_gpu_hours,
            self.cpu_used_cores,
        )
        if any(column.shape != (n,) for column in columns) or self.shares.shape != (n, 4):
            raise ValueError("Pod table columns must have one value per row")
        _check_codes(self.cluster, len(self.clusters), "cluster")
        _check_codes(self.spec, len(self.specs), "spec")
        _check_codes(self.job_type, len(JOB_TYPES), "job type")
        _check_codes(self.priority, len(PRIORITIES), "priority")
        if n and self.hour.min() < 0:
            raise ValueError("Hours must be nonnegative")
        for name in ("gpu_hours", "null_util_gpu_hours", "shares", "cpu_used_cores"):
            values = getattr(self, name)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{name} must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class ServerTable:
    """Installed GPUs and CPU cores per (hour, cluster, GPU model), codes as in ``PodTable``."""

    hour: NDArray[np.int64]
    cluster: NDArray[np.int64]
    spec: NDArray[np.int64]
    gpu_count: NDArray[np.float64]
    cpu_cores: NDArray[np.float64]

    def __post_init__(self) -> None:
        n = self.hour.shape[0]
        columns = (self.cluster, self.spec, self.gpu_count, self.cpu_cores)
        if any(column.shape != (n,) for column in columns):
            raise ValueError("Server table columns must have one value per row")
        if n and (self.hour.min() < 0 or self.cluster.min() < 0 or self.spec.min() < 0):
            raise ValueError("Server codes and hours must be nonnegative")


def _sum_by(
    index: NDArray[np.int64], weights: NDArray[np.float64], size: int
) -> NDArray[np.float64]:
    """Weighted counts as floats, also when no index is given."""
    return np.bincount(index, weights=weights, minlength=size).astype(np.float64)


def _check_codes(codes: NDArray[np.int64], size: int, name: str) -> None:
    if codes.size and (codes.min() < 0 or codes.max() >= size):
        raise ValueError(f"{name} codes must index the {size} labels")


def encode(values: Iterable[str], labels: Sequence[str]) -> NDArray[np.int64]:
    """Codes of ``values`` in ``labels``; an unknown value is an error."""
    index = {label: code for code, label in enumerate(labels)}
    try:
        return np.array([index[value] for value in values], dtype=np.int64)
    except KeyError as missing:
        raise ValueError(f"Unknown label {missing.args[0]!r}") from None


def curve_weights(knot_values: Sequence[float]) -> NDArray[np.float64]:
    """Weights c with sum(w * g(u)) = sum_b c_b * S_b for g piecewise linear on the knots."""
    values = np.asarray(knot_values, dtype=np.float64)
    if values.shape != (len(KNOTS),) or values[0] != 0.0:
        raise ValueError("A curve has one value per knot and starts at zero")
    slopes = np.diff(values) / np.diff(np.asarray(KNOTS))
    return np.concatenate([[slopes[0]], np.diff(slopes)])


def rated_power_w(spec: str) -> float:
    """Central rated power of a GPU model; anonymized XPU buckets take their range midpoint."""
    if spec in RATED_W:
        return RATED_W[spec]
    if spec.startswith("XPU"):
        return sum(XPU_RANGE_W) / 2
    return DEFAULT_RATED_W


def draw_rated_power_w(spec: str, gen: np.random.Generator) -> float:
    """One Monte Carlo rating, with the ranges of Beyond Scalar Flexibility."""
    if spec in RATED_RANGE_W:
        return float(gen.uniform(*RATED_RANGE_W[spec]))
    if spec in RATED_W:
        spread = RATED_RELATIVE_UNCERTAINTY
        return RATED_W[spec] * float(gen.uniform(1 - spread, 1 + spread))
    if spec.startswith("XPU"):
        return float(gen.uniform(*XPU_RANGE_W))
    return DEFAULT_RATED_W


@dataclass(frozen=True, slots=True)
class UtilizationModel:
    """Beyond Scalar Flexibility's utilization-to-power model (central values by default).

    ``online_floor`` is the total draw of online inference as a fraction of rated power at
    zero utilization; the curve is compressed so its saturation value is unchanged. Host
    power is linear in CPU cores. ``anchored`` selects the job-type curves; otherwise g(u) = u.
    """

    rated_w: tuple[float, ...]
    idle_fraction: float = 0.20
    null_util_level: float = 0.30
    online_floor: float | None = 0.43
    host_idle_w_per_core: float = 1.5
    host_peak_w_per_core: float = 4.0
    anchored: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.idle_fraction < 1:
            raise ValueError("idle_fraction must lie in [0, 1)")
        if self.host_peak_w_per_core < self.host_idle_w_per_core:
            raise ValueError("Host peak draw must not be below idle draw")


@dataclass(frozen=True, slots=True)
class RatioModel:
    """Our V100 power sheet as fractions of rated power, applied to every GPU model.

    Defaults: active 240 W, allocated idle 60 W and bare idle 30 W of 300 W, and a 560 W host
    per eight GPUs (``configs/base.yaml``). Standby pods hold their GPUs at allocated idle.
    """

    rated_w: tuple[float, ...]
    active_fraction: float = 0.80
    allocated_idle_fraction: float = 0.20
    bare_idle_fraction: float = 0.10
    host_fraction_per_gpu: float = 560 / (8 * 300)

    def __post_init__(self) -> None:
        if not 0 <= self.bare_idle_fraction <= self.active_fraction:
            raise ValueError("Bare idle draw must lie between zero and the active draw")
        if self.host_fraction_per_gpu < 0 or self.allocated_idle_fraction < 0:
            raise ValueError("Host and allocated idle draws must be nonnegative")


def central_models(specs: Sequence[str]) -> tuple[UtilizationModel, RatioModel]:
    rated = tuple(rated_power_w(spec) for spec in specs)
    return UtilizationModel(rated), RatioModel(rated)


def draw_models(
    specs: Sequence[str], gen: np.random.Generator
) -> tuple[UtilizationModel, RatioModel]:
    """One joint Monte Carlo draw; both models see the same GPU ratings.

    Utilization-model ranges are those of Beyond Scalar Flexibility. Ratio-model ranges are
    those of our parameter sheet: active 0.70 to 0.87 of rated power, allocated idle 0.14 to
    0.31, bare idle 22 to 40 W of 300 W, host 560 to 900 W per eight GPUs.
    """
    rated = tuple(draw_rated_power_w(spec, gen) for spec in specs)
    utilization = UtilizationModel(
        rated,
        idle_fraction=float(gen.uniform(0.15, 0.25)),
        null_util_level=float(gen.uniform(0.10, 0.50)),
        online_floor=float(gen.uniform(0.35, 0.50)),
        host_idle_w_per_core=float(gen.uniform(1.0, 2.0)),
        host_peak_w_per_core=float(gen.uniform(3.0, 6.0)),
        anchored=bool(gen.random() < 0.5),
    )
    ratio = RatioModel(
        rated,
        active_fraction=float(gen.uniform(0.70, 0.87)),
        allocated_idle_fraction=float(gen.uniform(0.14, 0.31)),
        bare_idle_fraction=float(gen.uniform(22.0, 40.0)) / 300,
        host_fraction_per_gpu=float(gen.uniform(560.0, 900.0)) / (8 * 300),
    )
    return utilization, ratio


@dataclass(frozen=True, slots=True)
class Prepared:
    """Model-independent index structures, built once per pair of tables."""

    pod: PodTable
    n_hours: int
    cell: NDArray[np.int64]
    curve_group: NDArray[np.int64]
    online: NDArray[np.bool_]
    eligible: dict[str, NDArray[np.bool_]]
    gpu_cell: NDArray[np.int64]
    gpu_spec: NDArray[np.int64]
    installed_gpus: NDArray[np.float64]
    unallocated_gpus: NDArray[np.float64]
    cores_installed: NDArray[np.float64]
    cores_used: NDArray[np.float64]
    valid: NDArray[np.bool_]

    @property
    def n_clusters(self) -> int:
        return len(self.pod.clusters)


def eligibility_masks(pod: PodTable) -> dict[str, NDArray[np.bool_]]:
    """Removable rows: ``spot`` is every low-priority pod (the paper's central mapping);
    ``batch`` adds high-priority training and offline inference (its shift layer). Standby
    pods are never removable."""
    active = ~pod.standby
    spot = active & (pod.priority == LP)
    checkpointable = (pod.job_type == TRAINING) | (pod.job_type == OFFLINE)
    batch = spot | (active & (pod.priority == HP) & checkpointable)
    return {SPOT: spot, BATCH: batch}


def prepare(pod: PodTable, server: ServerTable, n_hours: int | None = None) -> Prepared:
    """Index both tables by (cluster, hour); an hour is valid if it has servers and GPU-hours."""
    if server.cluster.size and server.cluster.max() >= len(pod.clusters):
        raise ValueError("Server cluster codes must index the pod table's clusters")
    if server.spec.size and server.spec.max() >= len(pod.specs):
        raise ValueError("Server GPU model codes must index the pod table's models")
    last = max(int(pod.hour.max(initial=-1)), int(server.hour.max(initial=-1)))
    hours = last + 1 if n_hours is None else n_hours
    if hours <= last:
        raise ValueError("n_hours must cover every row")
    n_clusters, n_specs = len(pod.clusters), len(pod.specs)
    cell = pod.cluster * hours + pod.hour
    curve_group = np.where(pod.job_type <= OFFLINE, pod.job_type, 3)

    # Unallocated GPUs per (cluster, model, hour): installed minus all used GPU-hours, at least 0.
    size = n_clusters * n_specs * hours
    pod_key = (pod.cluster * n_specs + pod.spec) * hours + pod.hour
    server_key = (server.cluster * n_specs + server.spec) * hours + server.hour
    used = _sum_by(pod_key, pod.gpu_hours, size)
    installed = _sum_by(server_key, server.gpu_count, size)
    keys = np.flatnonzero(installed > 0)
    unallocated = np.clip(installed[keys] - used[keys], 0.0, None)
    gpu_spec = (keys // hours) % n_specs
    gpu_cell = (keys // (hours * n_specs)) * hours + keys % hours

    cores_installed = _sum_by(
        server.cluster * hours + server.hour, server.cpu_cores, n_clusters * hours
    )
    active = ~pod.standby
    cores_used = _sum_by(cell[active], pod.cpu_used_cores[active], n_clusters * hours)
    gpu_hours_by_hour = _sum_by(pod.hour, pod.gpu_hours, hours)
    has_servers = np.bincount(server.hour, minlength=hours) > 0
    return Prepared(
        pod=pod,
        n_hours=hours,
        cell=cell,
        curve_group=curve_group,
        online=pod.job_type == ONLINE,
        eligible=eligibility_masks(pod),
        gpu_cell=gpu_cell,
        gpu_spec=gpu_spec,
        installed_gpus=installed[keys],
        unallocated_gpus=unallocated,
        cores_installed=cores_installed,
        cores_used=cores_used,
        valid=(gpu_hours_by_hour > 0) & has_servers,
    )


@dataclass(frozen=True, slots=True)
class ClusterSeries:
    """Hourly mean watts per cluster (rows) and hour (columns); invalid hours are NaN."""

    it_w: NDArray[np.float64]
    workload_w: NDArray[np.float64]
    relief_w: dict[str, NDArray[np.float64]]
    valid: NDArray[np.bool_]

    def fleet(self, clusters: Sequence[int] | None = None) -> "ClusterSeries":
        """The sum over the given clusters (all by default) as a one-row series."""
        rows = list(range(self.it_w.shape[0])) if clusters is None else list(clusters)

        def total(values: NDArray[np.float64]) -> NDArray[np.float64]:
            summed = np.nansum(values[rows], axis=0, keepdims=True)
            summed[:, ~self.valid] = np.nan
            return summed

        return ClusterSeries(
            total(self.it_w),
            total(self.workload_w),
            {name: total(values) for name, values in self.relief_w.items()},
            self.valid,
        )


def _grid(
    prep: Prepared, cells: NDArray[np.int64], weights: NDArray[np.float64]
) -> NDArray[np.float64]:
    flat = _sum_by(cells, weights, prep.n_clusters * prep.n_hours)
    return flat.reshape(prep.n_clusters, prep.n_hours)


def _series(
    prep: Prepared,
    workload_rows: NDArray[np.float64],
    removable_rows: NDArray[np.float64],
    overhead: NDArray[np.float64],
) -> ClusterSeries:
    workload = _grid(prep, prep.cell, workload_rows)
    it = workload + overhead.reshape(prep.n_clusters, prep.n_hours)
    relief = {
        name: _grid(prep, prep.cell[mask], removable_rows[mask])
        for name, mask in prep.eligible.items()
    }
    for values in (it, workload, *relief.values()):
        values[:, ~prep.valid] = np.nan
    return ClusterSeries(it, workload, relief, prep.valid)


def utilization_rows(
    prep: Prepared, model: UtilizationModel
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-row workload power and its active (idle-retained removable) part."""
    pod = prep.pod
    rated = np.asarray(model.rated_w, dtype=np.float64)
    if rated.shape != (len(pod.specs),):
        raise ValueError("One rating per GPU model")
    curves = ANCHORED_CURVES if model.anchored else (LINEAR_CURVE,) * 4
    weights = np.stack([curve_weights(curve) for curve in curves])
    span = (pod.shares * weights[prep.curve_group]).sum(axis=1)
    span += pod.null_util_gpu_hours * model.null_util_level
    phi = model.idle_fraction
    if model.online_floor is not None:
        floor = max(0.0, (model.online_floor - phi) / (1 - phi))
        if floor > 0:
            saturation = curves[ONLINE][-1]
            scale = max(0.0, 1.0 - floor / saturation)
            span = np.where(prep.online, floor * pod.gpu_hours + scale * span, span)
    rated_rows = rated[pod.spec]
    active = np.where(pod.standby, 0.0, rated_rows * (1 - phi) * span)
    return rated_rows * phi * pod.gpu_hours + active, active


def utilization_series(prep: Prepared, model: UtilizationModel) -> ClusterSeries:
    """IT power and idle-retained removable power under Beyond Scalar Flexibility's model."""
    workload, active = utilization_rows(prep, model)
    rated = np.asarray(model.rated_w, dtype=np.float64)
    phi = model.idle_fraction
    cells = prep.n_clusters * prep.n_hours
    idle = _sum_by(
        prep.gpu_cell,
        prep.unallocated_gpus * rated[prep.gpu_spec] * phi,
        cells,
    )
    host = prep.cores_installed * model.host_idle_w_per_core + prep.cores_used * (
        model.host_peak_w_per_core - model.host_idle_w_per_core
    )
    return _series(prep, workload, active, idle + host)


def ratio_series(prep: Prepared, model: RatioModel) -> ClusterSeries:
    """IT power and pause-to-bare-idle removable power under our V100 ratios."""
    pod = prep.pod
    rated = np.asarray(model.rated_w, dtype=np.float64)
    if rated.shape != (len(pod.specs),):
        raise ValueError("One rating per GPU model")
    rated_rows = rated[pod.spec]
    level = np.where(pod.standby, model.allocated_idle_fraction, model.active_fraction)
    workload = rated_rows * level * pod.gpu_hours
    removable = np.where(
        pod.standby,
        0.0,
        rated_rows * (model.active_fraction - model.bare_idle_fraction) * pod.gpu_hours,
    )
    cells = prep.n_clusters * prep.n_hours
    rated_gpus = rated[prep.gpu_spec]
    overhead = _sum_by(
        prep.gpu_cell,
        prep.unallocated_gpus * rated_gpus * model.bare_idle_fraction
        + prep.installed_gpus * rated_gpus * model.host_fraction_per_gpu,
        cells,
    )
    return _series(prep, workload, removable, overhead)


def removable_by_class(prep: Prepared, model: UtilizationModel) -> dict[str, NDArray[np.float64]]:
    """Fleet hourly active power of spot pods and of high-priority training and offline
    inference pods, as the paper's envelope reports them; invalid hours are NaN."""
    pod = prep.pod
    _, active = utilization_rows(prep, model)
    shift = prep.eligible[BATCH] & ~prep.eligible[SPOT]
    classes = {
        SPOT: prep.eligible[SPOT],
        "training": shift & (pod.job_type == TRAINING),
        "offline": shift & (pod.job_type == OFFLINE),
    }
    out = {}
    for name, mask in classes.items():
        values = _sum_by(pod.hour[mask], active[mask], prep.n_hours)
        values[~prep.valid] = np.nan
        out[name] = values
    return out
