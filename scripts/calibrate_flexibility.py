"""Position the event depth and duration grid against production flexibility statistics.

Reads the Beyond Scalar Flexibility statistics of the Alibaba cluster-trace-gpu-v2026 (fetched
by ``scripts/fetch_flexibility.py``) and the raw Helios archive, and writes to ``--out``:

* ``summary.csv``: dependable relief (MW and share of IT power), feasible depth quantiles and
  Pr[d* >= depth] for every model, eligibility set, scope, start restriction, duration and
  level, with the central value and the Monte Carlo and block-bootstrap band. ``depth`` and
  ``exceed`` hold a cap set from the load at the start (our events); ``depth_mean`` and
  ``exceed_mean`` hold a cap set from the mean load over the event window;
* ``duration_factor.csv``: relief and depth at each duration relative to one hour;
* ``clusters.csv``: cluster sizes and workload mix;
* ``validation.json``: the paper's published figures recomputed from the same statistics;
* ``helios.json``: the in-domain ceiling from recorded Venus occupancy;
* ``manifest.json``: inputs, parameters and runtime.

Reading parquet needs pyarrow (``uv run --group analysis``).
"""

import argparse
import csv
import hashlib
import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from fairdr.flexibility.trace import (
    BATCH,
    ELIGIBILITY,
    JOB_TYPES,
    PRIORITIES,
    SPOT,
    TRAINING,
    ClusterSeries,
    PodTable,
    Prepared,
    ServerTable,
    central_models,
    draw_models,
    prepare,
    ratio_series,
    removable_by_class,
    utilization_series,
)
from fairdr.flexibility.windows import (
    block_indices,
    empirical_cap,
    exceedance,
    feasible_depth,
    finite,
    lower_quantile,
    relief_floor,
    relief_share,
    required_pause_share,
    select_starts,
    window_min,
)
from fairdr.rng import DrawKey, generator
from fairdr.workload.events import DEPTH_PERCENT, DURATION_HOURS, CalendarSpec, event_days
from fairdr.workload.venus_occupancy import (
    NodePower,
    cluster_power,
    cohort_persistence,
    hourly_occupancy,
    read_intervals,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "alibaba-flexibility"
HELIOS = ROOT / "data" / "raw" / "helios"
SCENARIO = ROOT / "configs" / "scenarios" / "venus_full_all15.yaml"
OUT = ROOT / "data" / "results" / "flexibility-calibration"

ALPHAS = (0.5, 0.9, 0.95, 0.99)
PAPER_DURATIONS = (1, 2, 4, 8, 24)
MODELS = ("utilization", "ratio")
RESTRICTIONS: dict[str, tuple[int, ...] | None] = {"all": None, "start_14_16": (14, 15, 16)}
BLOCK_HOURS = 168
PAPER_MIN_CLUSTER_MW = 0.02
PUE = 1.2
VENUS_WINDOW = (datetime(2020, 9, 1), datetime(2020, 9, 27))
MW = 1e-6

Key = tuple[str, str, str, str, str, int, float]
FloatArray = NDArray[np.float64]


# ---------------------------------------------------------------- loading


def _codes(column: Any, labels: Sequence[str]) -> NDArray[np.int64]:
    """Codes of a pyarrow string column in ``labels``, via dictionary encoding."""
    encoded = column.dictionary_encode().combine_chunks()
    if encoded.null_count:
        raise ValueError("Categorical columns must not contain nulls")
    index = {label: code for code, label in enumerate(labels)}
    try:
        remap = np.array([index[value] for value in encoded.dictionary.to_pylist()], np.int64)
    except KeyError as missing:
        raise ValueError(f"Unknown label {missing.args[0]!r}") from None
    return remap[encoded.indices.to_numpy(zero_copy_only=False)]


def _numbers(table: Any, name: str) -> FloatArray:
    return np.asarray(table.column(name).to_numpy(), dtype=np.float64)


def load_tables(raw: Path) -> tuple[PodTable, ServerTable]:
    import pyarrow.parquet as pq  # pyright: ignore[reportMissingImports]

    pod = pq.read_table(raw / "pod_hourly_agg.parquet")
    server = pq.read_table(raw / "server_hourly_agg.parquet")
    clusters = tuple(
        sorted(
            set(pod.column("cluster_id").to_pylist()) | set(server.column("cluster_id").to_pylist())
        )
    )
    specs = tuple(
        sorted(
            set(pod.column("gpu_spec_public").to_pylist())
            | set(server.column("gpu_spec_public").to_pylist())
        )
    )
    states = pod.column("state_public").to_pylist()
    pod_table = PodTable(
        clusters=clusters,
        specs=specs,
        hour=(_numbers(pod, "day") * 24 + _numbers(pod, "hour")).astype(np.int64),
        cluster=_codes(pod.column("cluster_id"), clusters),
        spec=_codes(pod.column("gpu_spec_public"), specs),
        job_type=_codes(pod.column("job_type_public"), JOB_TYPES),
        priority=_codes(pod.column("priority_class"), PRIORITIES),
        standby=np.array([state == "Standby" for state in states]),
        gpu_hours=_numbers(pod, "gpu_hours"),
        null_util_gpu_hours=_numbers(pod, "gpu_hours_null_util"),
        shares=np.column_stack([_numbers(pod, f"S{knot}") for knot in (0, 25, 50, 75)]),
        cpu_used_cores=_numbers(pod, "cpu_used_cores"),
    )
    server_table = ServerTable(
        hour=(_numbers(server, "day") * 24 + _numbers(server, "hour")).astype(np.int64),
        cluster=_codes(server.column("cluster_id"), clusters),
        spec=_codes(server.column("gpu_spec_public"), specs),
        gpu_count=_numbers(server, "gpu_count"),
        cpu_cores=_numbers(server, "cpu_capacity_cores"),
    )
    return pod_table, server_table


# ---------------------------------------------------------------- clusters


@dataclass(frozen=True, slots=True)
class Profile:
    cluster: str
    mean_gpus: float
    training_share: float
    spot_share: float
    batch_share: float
    online_share: float


def profiles(prep: Prepared) -> list[Profile]:
    """Mean allocated GPUs (non-standby GPU-hours per valid hour) and workload mix."""
    pod = prep.pod
    active = ~pod.standby
    valid_hours = int(prep.valid.sum())
    out = []
    for code, cluster in enumerate(pod.clusters):
        rows = active & (pod.cluster == code)
        total = float(pod.gpu_hours[rows].sum())

        def share(mask: NDArray[np.bool_], rows: NDArray[np.bool_] = rows, total=total) -> float:
            return float(pod.gpu_hours[rows & mask].sum()) / total if total > 0 else 0.0

        out.append(
            Profile(
                cluster,
                total / valid_hours,
                share(pod.job_type == TRAINING),
                share(prep.eligible[SPOT]),
                share(prep.eligible[BATCH]),
                share(pod.job_type == JOB_TYPES.index("online_inference")),
            )
        )
    return out


def short(cluster: str) -> str:
    return cluster[:8]


# ---------------------------------------------------------------- statistics


@dataclass(frozen=True, slots=True)
class Scopes:
    """Single clusters evaluated alone and the pooled groups of them."""

    clusters: tuple[int, ...]
    groups: dict[str, tuple[int, ...]]


def evaluate(
    series_by_model: dict[str, ClusterSeries],
    scopes: Scopes,
    durations: Sequence[int],
    index: NDArray[np.intp] | None = None,
) -> dict[Key, float]:
    """Every statistic for one parameter draw and one bootstrap resample of start hours."""
    out: dict[Key, float] = {}
    for model, series in series_by_model.items():
        fleet = series.fleet()
        for eligibility in ELIGIBILITY:
            units: dict[str, tuple[FloatArray, FloatArray]] = {
                "fleet": (fleet.it_w[0], fleet.relief_w[eligibility][0])
            }
            for code in scopes.clusters:
                units[f"cluster:{code}"] = (
                    series.it_w[code],
                    series.relief_w[eligibility][code],
                )
            for name, (power, relief) in units.items():
                out[("mean_it_mw", model, eligibility, name, "all", 0, 0.0)] = float(
                    np.nanmean(power) * MW
                )
                out[("mean_relief_mw", model, eligibility, name, "all", 0, 0.0)] = float(
                    np.nanmean(relief) * MW
                )
            for hours in durations:
                per_unit = {
                    name: (
                        relief_floor(relief, hours) * MW,
                        relief_share(power, relief, hours),
                        feasible_depth(power, relief, hours),
                        feasible_depth(power, relief, hours, reference="mean"),
                    )
                    for name, (power, relief) in units.items()
                }
                for restriction, hours_of_day in RESTRICTIONS.items():
                    chosen = {
                        name: [select_starts(part, index, hours_of_day) for part in arrays]
                        for name, arrays in per_unit.items()
                    }
                    head = (model, eligibility, "", restriction, hours)
                    for name, arrays in chosen.items():
                        _collect(out, (*head[:2], name, *head[3:]), arrays, with_mw=True)
                    for group, members in scopes.groups.items():
                        pooled = [
                            np.concatenate([chosen[f"cluster:{code}"][part] for code in members])
                            for part in range(4)
                        ]
                        _collect(
                            out, (*head[:2], f"pooled:{group}", *head[3:]), pooled, with_mw=False
                        )
    return out


def _collect(
    out: dict[Key, float],
    head: tuple[str, str, str, str, int],
    arrays: list[FloatArray],
    *,
    with_mw: bool,
) -> None:
    model, eligibility, scope, restriction, hours = head
    floor_mw, share, depth, depth_mean = arrays
    for alpha in ALPHAS:
        if with_mw:
            out[("relief_mw", model, eligibility, scope, restriction, hours, alpha)] = (
                lower_quantile(floor_mw, alpha)
            )
        out[("relief_share", model, eligibility, scope, restriction, hours, alpha)] = (
            lower_quantile(share, alpha)
        )
        for quantity, values in (("depth", depth), ("depth_mean", depth_mean)):
            out[(quantity, model, eligibility, scope, restriction, hours, alpha)] = lower_quantile(
                values, alpha
            )
    thresholds = [p / 100 for p in DEPTH_PERCENT]
    for quantity, values in (("exceed", depth), ("exceed_mean", depth_mean)):
        for percent, probability in zip(DEPTH_PERCENT, exceedance(values, thresholds), strict=True):
            out[(quantity, model, eligibility, scope, restriction, hours, float(percent))] = (
                probability
            )


def model_series(prep: Prepared, models: tuple[Any, Any]) -> dict[str, ClusterSeries]:
    utilization, ratio = models
    return {
        "utilization": utilization_series(prep, utilization),
        "ratio": ratio_series(prep, ratio),
    }


def band(values: FloatArray) -> tuple[float, float, float]:
    kept = finite(values)
    if not kept.size:
        return (math.nan, math.nan, math.nan)
    low, mid, high = np.quantile(kept, [0.05, 0.5, 0.95])
    return float(low), float(mid), float(high)


def duration_factors(keys: list[Key], base: FloatArray, draws: FloatArray) -> list[dict[str, Any]]:
    """Relief and depth at each duration over their one-hour value, central and banded."""
    position = {key: i for i, key in enumerate(keys)}
    rows = []
    for key in keys:
        quantity, model, eligibility, scope, restriction, hours, level = key
        if quantity not in ("relief_mw", "relief_share", "depth", "depth_mean") or hours == 1:
            continue
        one = position.get((quantity, model, eligibility, scope, restriction, 1, level))
        if one is None:
            continue
        i = position[key]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = draws[:, i] / draws[:, one]
        rows.append(
            {
                "quantity": quantity,
                "model": model,
                "eligibility": eligibility,
                "scope": scope,
                "restriction": restriction,
                "hours": hours,
                "level": level,
                "factor": base[i] / base[one] if base[one] else math.nan,
                **dict(zip(("p05", "p50", "p95"), band(ratios), strict=True)),
            }
        )
    return rows


# ---------------------------------------------------------------- validation


def _relative(ours: float, published: float) -> float:
    return (ours - published) / published if published else math.nan


def validate(
    prep: Prepared, raw: Path, central: dict[str, ClusterSeries], utilization_model: Any
) -> dict[str, Any]:
    """Recompute the paper's figures from the same statistics and compare."""
    import pyarrow.parquet as pq  # pyright: ignore[reportMissingImports]

    series = central["utilization"]
    spot = series.relief_w[SPOT]
    means = np.nanmean(spot, axis=1) * MW
    selected = [int(c) for c in np.argsort(-means) if means[c] >= PAPER_MIN_CLUSTER_MW]
    fleet = np.nansum(spot[selected], axis=0) * MW
    fleet[~prep.valid] = np.nan
    published = {
        (row["scope"], int(row["n"]), int(row["h"]), float(row["alpha"])): row
        for row in pq.read_table(raw / "k_surface.parquet").to_pylist()
    }
    k_rows = []
    for hours in PAPER_DURATIONS:
        floor = window_min(fleet, hours)
        singles = [window_min(np.where(prep.valid, spot[c] * MW, np.nan), hours) for c in selected]
        for alpha in ALPHAS:
            ours = lower_quantile(floor, alpha)
            paper = published[("fleet", len(selected), hours, alpha)]
            single_k = float(np.mean([lower_quantile(s, alpha) for s in singles]))
            single_mean = float(np.mean(means[selected]))
            paper_single = published[("random", 1, hours, alpha)]
            k_rows.append(
                {
                    "hours": hours,
                    "alpha": alpha,
                    "fleet_k_mw": ours,
                    "paper_fleet_k_mw": paper["k_obs"],
                    "fleet_firmness": ours / float(np.nanmean(fleet)),
                    "paper_fleet_firmness": paper["firm_obs"],
                    "single_cluster_firmness": single_k / single_mean,
                    "paper_single_cluster_firmness": paper_single["firm_obs"],
                    "relative_difference_k": _relative(ours, paper["k_obs"]),
                }
            )
    fleet_series = series.fleet()
    it_mw = fleet_series.it_w[0] * MW
    workload_mw = fleet_series.workload_w[0] * MW
    a1 = json.loads((raw / "a1_load_summary.json").read_text(encoding="utf-8"))
    hourly = pq.read_table(raw / "fleet_hourly_power.parquet").to_pydict()
    paper_base = np.array(hourly["base_mw"], dtype=np.float64)
    have = np.array(hourly["have"], dtype=bool)
    both = have & prep.valid[: have.size]
    facility = PUE * it_mw[: have.size]
    classes = removable_by_class(prep, utilization_model)
    a5 = json.loads((raw / "a5_envelope_summary.json").read_text(encoding="utf-8"))
    components = a5["mean_components_mw"]["power_curves"]
    envelope = (classes[SPOT] + classes["training"] + classes["offline"]) * MW
    cap_rows = []
    with (raw / "capacity_grid.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != "power_curves":
                continue
            fractions = (float(row["training_fraction"]), float(row["offline_fraction"]))
            if fractions not in ((0.0, 0.0), (1.0, 1.0)):
                continue
            hours, coverage = int(row["hours"]), float(row["coverage"])
            total = classes[SPOT] + fractions[0] * classes["training"]
            total = (total + fractions[1] * classes["offline"]) * MW
            ours = empirical_cap(window_min(total, hours), coverage)
            cap_rows.append(
                {
                    "training_fraction": fractions[0],
                    "offline_fraction": fractions[1],
                    "hours": hours,
                    "coverage": coverage,
                    "ours_mw": ours,
                    "paper_mw": float(row["combined_mw"]),
                    "relative_difference": _relative(ours, float(row["combined_mw"])),
                }
            )
    return {
        "paper_clusters": [short(prep.pod.clusters[c]) for c in selected],
        "dependable_relief": k_rows,
        "max_abs_relative_difference_k": max(abs(r["relative_difference_k"]) for r in k_rows),
        "mean_eligible_mw": {"ours": float(np.nanmean(fleet)), "paper": 3.53085274373735},
        "fleet_means_mw": {
            "it": float(np.nanmean(it_mw)),
            "facility_at_pue_1_2": float(np.nanmean(PUE * it_mw)),
            "paper_facility_base": a1["mean_mw"]["base"],
            "workload": float(np.nanmean(workload_mw)),
            "paper_workload": components["workload"],
            "spot_active": float(np.nanmean(classes[SPOT]) * MW),
            "paper_spot_active": components["lp_active"],
            "training_active": float(np.nanmean(classes["training"]) * MW),
            "paper_training_active": components["training_active"],
            "offline_active": float(np.nanmean(classes["offline"]) * MW),
            "paper_offline_active": components["offline_active"],
        },
        "hourly_facility": {
            "hours_compared": int(both.sum()),
            "hours_valid_here_not_in_paper": int((prep.valid[: have.size] & ~have).sum()),
            "hours_valid_in_paper_not_here": int((have & ~prep.valid[: have.size]).sum()),
            "max_abs_difference_mw": float(np.max(np.abs(facility[both] - paper_base[both]))),
        },
        "full_envelope_caps": cap_rows,
        "max_abs_relative_difference_caps": max(abs(r["relative_difference"]) for r in cap_rows),
        "envelope_mean_mw": float(np.nanmean(envelope)),
    }


# ---------------------------------------------------------------- Helios


def anchor_starts(window_start: date) -> list[tuple[date, int]]:
    """Every event day of the largest calendar, with its 15:00 start hour in the window."""
    spec = CalendarSpec(frequency=10)
    return [(day, (day - window_start).days * 24 + spec.start_hour) for day in event_days(spec)]


def helios_ceiling(
    helios: Path, scenario: Path, replicates: int, root_seed: int, durations: Sequence[int]
) -> dict[str, Any]:
    """Feasible depth with every running job paused and every node on, from recorded Venus
    occupancy of the scenario's tenants over 1 to 26 September 2020."""
    config = yaml.safe_load(scenario.read_text(encoding="utf-8"))
    tenants = frozenset(t["tenant"] for t in config["topology"]["tenants"])
    nodes = sum(len(t["node_ids"]) for t in config["topology"]["tenants"])
    per_node = int(config["topology"]["gpus_per_node"])
    sheet = config["power"]
    begin, end = VENUS_WINDOW
    n_hours = int((end - begin) / timedelta(hours=1))
    intervals = read_intervals(helios, tenants, begin, end)
    occupancy = hourly_occupancy(intervals, n_hours)
    central = NodePower(
        nodes, per_node, sheet["host_w"], sheet["bare_idle_w"], 0.8 * sheet["gpu_tdp_w"]
    )

    def statistics(power: NodePower, index: NDArray[np.intp] | None) -> dict[Key, float]:
        it, relief = cluster_power(occupancy, power)
        out: dict[Key, float] = {}
        for hours in durations:
            depths = {
                ("depth", "exceed"): feasible_depth(it, relief, hours),
                ("depth_mean", "exceed_mean"): feasible_depth(it, relief, hours, "mean"),
            }
            for restriction, hours_of_day in RESTRICTIONS.items():
                head = ("venus", "all_jobs", "cluster", restriction, hours)
                for (quantile_name, exceed_name), depth in depths.items():
                    chosen = select_starts(depth, index, hours_of_day)
                    for alpha in ALPHAS:
                        out[(quantile_name, *head, alpha)] = lower_quantile(chosen, alpha)
                    for percent, probability in zip(
                        DEPTH_PERCENT,
                        exceedance(chosen, [p / 100 for p in DEPTH_PERCENT]),
                        strict=True,
                    ):
                        out[(exceed_name, *head, float(percent))] = probability
                for percent in DEPTH_PERCENT:
                    need = select_starts(
                        required_pause_share(it, relief, hours, percent / 100),
                        index,
                        hours_of_day,
                    )
                    out[("pause_share_p50", *head, float(percent))] = lower_quantile(need, 0.5)
                    out[("pause_share_p95", *head, float(percent))] = lower_quantile(need, 0.05)
        return out

    base = statistics(central, None)
    keys = list(base)
    draws = np.full((replicates, len(keys)), np.nan)
    for b in range(replicates):
        gen = generator(DrawKey(root_seed, "flexibility.venus", f"replicate.{b}"))
        power = NodePower(
            nodes,
            per_node,
            float(gen.uniform(560.0, 900.0)),
            float(gen.uniform(22.0, 40.0)),
            float(gen.uniform(0.70, 0.87)) * sheet["gpu_tdp_w"],
        )
        index = block_indices(n_hours, BLOCK_HOURS, gen)
        values = statistics(power, index)
        draws[b] = [values.get(key, math.nan) for key in keys]
    it, relief = cluster_power(occupancy, central)
    anchors = []
    for day, start in anchor_starts(begin.date()):
        row: dict[str, Any] = {"day": day.isoformat(), "start_hour": start}
        row["occupied_gpus"] = float(occupancy[start])
        for hours in (4, 10):
            row[f"depth_{hours}h"] = float(feasible_depth(it, relief, hours)[start])
        anchors.append(row)
    starts = np.arange(n_hours - max(durations) + 1, dtype=np.float64)
    persistence = {
        str(hours): {
            restriction: lower_quantile(
                select_starts(cohort_persistence(intervals, starts, hours), None, hours_of_day),
                0.5,
            )
            for restriction, hours_of_day in RESTRICTIONS.items()
        }
        for hours in durations
    }
    return {
        "tenants": sorted(tenants),
        "nodes": nodes,
        "gpus": central.gpus,
        "window": [begin.isoformat(), end.isoformat()],
        "jobs": int(intervals.gpus.size),
        "occupancy": {
            "mean": float(occupancy.mean()),
            "p05": float(np.quantile(occupancy, 0.05)),
            "p50": float(np.quantile(occupancy, 0.5)),
            "p95": float(np.quantile(occupancy, 0.95)),
            "max": float(occupancy.max()),
            "hours_above_installed": int((occupancy > central.gpus).sum()),
        },
        "central_power_w": {
            "floor": central.floor_w,
            "mean_it": float(it.mean()),
            "mean_removable": float(relief.mean()),
        },
        "statistics": [_row(key, base[key], draws[:, i]) for i, key in enumerate(keys)],
        "anchor_days": anchors,
        "median_cohort_persistence": persistence,
    }


# ---------------------------------------------------------------- output


def _row(key: Key, base: float, draws: FloatArray) -> dict[str, Any]:
    quantity, model, eligibility, scope, restriction, hours, level = key
    low, mid, high = band(draws)
    return {
        "quantity": quantity,
        "model": model,
        "eligibility": eligibility,
        "scope": scope,
        "restriction": restriction,
        "hours": hours,
        "level": level,
        "central": base,
        "p05": low,
        "p50": mid,
        "p95": high,
    }


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_of(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def rename_scopes(rows: list[dict[str, Any]], clusters: Sequence[str]) -> None:
    for row in rows:
        if row["scope"].startswith("cluster:"):
            row["scope"] = "cluster:" + short(clusters[int(row["scope"].split(":")[1])])


def run(args: argparse.Namespace, log: Callable[[str], None] = print) -> dict[str, Any]:
    started = time.perf_counter()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    pod, server = load_tables(args.raw)
    prep = prepare(pod, server)
    log(f"{pod.hour.size} pod rows, {len(pod.clusters)} clusters, {int(prep.valid.sum())} hours")
    cluster_profiles = profiles(prep)
    major = tuple(code for code, p in enumerate(cluster_profiles) if p.mean_gpus >= args.major_gpus)
    heavy = tuple(c for c in major if cluster_profiles[c].training_share >= args.training_share)
    scopes = Scopes(major, {"clusters": major, "training_heavy": heavy})
    durations = tuple(sorted(set(DURATION_HOURS)))
    central = central_models(pod.specs)
    central_series = model_series(prep, central)
    base = evaluate(central_series, scopes, durations)
    keys = list(base)
    log(f"Central statistics: {len(keys)} values; {args.replicates} replicates follow")
    draws = np.full((args.replicates, len(keys)), np.nan)
    for b in range(args.replicates):
        models = draw_models(
            pod.specs, generator(DrawKey(args.seed, "flexibility.parameters", f"replicate.{b}"))
        )
        index = block_indices(
            prep.n_hours,
            BLOCK_HOURS,
            generator(DrawKey(args.seed, "flexibility.blocks", f"replicate.{b}")),
        )
        values = evaluate(model_series(prep, models), scopes, durations, index)
        draws[b] = [values.get(key, math.nan) for key in keys]
        if (b + 1) % 25 == 0:
            log(f"  replicate {b + 1}/{args.replicates}")
    base_values = np.array([base[key] for key in keys])
    summary = [_row(key, base[key], draws[:, i]) for i, key in enumerate(keys)]
    factors = duration_factors(keys, base_values, draws)
    rename_scopes(summary, pod.clusters)
    rename_scopes(factors, pod.clusters)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "duration_factor.csv", factors)
    write_csv(
        out / "clusters.csv",
        [
            {
                "cluster": short(p.cluster),
                "mean_gpus": p.mean_gpus,
                "training_share": p.training_share,
                "spot_share": p.spot_share,
                "batch_share": p.batch_share,
                "online_share": p.online_share,
                "single_cluster_scope": code in major,
                "training_heavy": code in heavy,
            }
            for code, p in enumerate(cluster_profiles)
        ],
    )
    validation = validate(prep, args.raw, central_series, central[0])
    (out / "validation.json").write_text(json.dumps(validation, indent=2) + "\n", "utf-8")
    log(
        "Validation: K within "
        f"{validation['max_abs_relative_difference_k']:.2e}, envelope caps within "
        f"{validation['max_abs_relative_difference_caps']:.2e} of the paper"
    )
    helios = helios_ceiling(args.helios, args.scenario, args.replicates, args.seed, durations)
    (out / "helios.json").write_text(json.dumps(helios, indent=2) + "\n", "utf-8")
    elapsed = time.perf_counter() - started
    manifest = {
        "inputs": {
            name: sha256_of(args.raw / name)
            for name in ("pod_hourly_agg.parquet", "server_hourly_agg.parquet")
        },
        "helios_archive": sha256_of(args.helios / "data.zip")
        if (args.helios / "data.zip").exists()
        else None,
        "scenario": str(args.scenario),
        "replicates": args.replicates,
        "root_seed": args.seed,
        "block_hours": BLOCK_HOURS,
        "durations": list(durations),
        "alphas": list(ALPHAS),
        "depth_percent": list(DEPTH_PERCENT),
        "single_cluster_min_gpus": args.major_gpus,
        "training_heavy_min_share": args.training_share,
        "single_clusters": [short(pod.clusters[c]) for c in major],
        "training_heavy": [short(pod.clusters[c]) for c in heavy],
        "seconds": round(elapsed, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    log(f"Wrote {out} in {elapsed:.0f} s")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--helios", type=Path, default=HELIOS)
    parser.add_argument("--scenario", type=Path, default=SCENARIO)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--major-gpus", type=float, default=1000.0, help="Single-cluster scope: mean GPUs"
    )
    parser.add_argument(
        "--training-share",
        type=float,
        default=0.20,
        help="Training-heavy: share of allocated GPU-hours in training",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
