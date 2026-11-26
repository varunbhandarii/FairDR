"""Generate the Venus scenario configurations from the quota table and materialized slices.

Nodes are numbered from 0 in tenant UTF-8 byte order within each scenario, with each
tenant's node count from the quota table. Writes to configs/scenarios:

- venus_full_all15.yaml: every tenant over the full window;
- venus_full_top5.yaml: the two-day sample's five tenants over the full window;
- venus_full_no_cancelled.yaml: every tenant without CANCELLED jobs;
- venus_top5_2day.yaml: the two-day sample.

The two derived slices go to data/interim with a provenance sidecar and a scheduler
history file, the full window's rows for their jobs: a job's estimate depends on the whole
recorded trace, not on which jobs a slice keeps, so EASY dispatch runs on every variant.
Every scenario runs until one day past the latest recorded end of its own jobs, read from
the raw trace, so every job can finish in the zero-event reference and no exposure set or
completion metric is cut off by the horizon. Materialize both slices first with
scripts/materialize_helios.py (with and without --full), which also writes their history
files, then run:

    uv run python scripts/generate_scenarios.py
"""

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import yaml

from fairdr.config import RunConfig, WorkloadConfig
from fairdr.workload.estimates import JobHistory, history_path, read_history, write_history
from fairdr.workload.helios import recorded_end_times

ROOT = Path(__file__).resolve().parents[1]
FULL = Path("data/interim/venus_full.csv")
SAMPLE = Path("data/interim/venus_top5_20200921.csv")
QUOTAS = Path("data/interim/venus_20200910_quota.csv")
RAW = Path("data/raw/helios")
OUTPUT = Path("configs/scenarios")
GPUS_PER_NODE = 8
TAIL = timedelta(days=1)
FEASIBILITY: dict[str, Any] = {
    "power": {"drain_empty_nodes": False},
    "checkpoint": {"interval_ms": None},
    "policy": {"name": "throughput-greedy"},
}
"""The two-day sample keeps the model its registered feasibility study ran with, including
FIFO dispatch; a run that wants EASY sets it as an overlay."""
ANCHOR: dict[str, Any] = {
    "power": {"drain_empty_nodes": True},
    "checkpoint": {"interval_ms": 1_800_000},
    "policy": {"name": "throughput-greedy"},
    "engine": {"dispatch": "easy"},
}
"""Full-window scenarios use the main experiments' model: draining on, a checkpoint every
30 minutes of useful execution, and EASY backfill dispatch."""
KEY_ORDER = (
    "schema_version",
    "root_seed",
    "workload_path",
    "horizon_ms",
    "topology",
    "power",
    "checkpoint",
    "policy",
    "engine",
    "workload",
    "sweep_sha256",
    "events",
)


def relative(root: Path, path: Path) -> Path:
    """A path inside the repository, relative to its root, as configurations store it."""
    resolved = (path if path.is_absolute() else root / path).resolve()
    try:
        return resolved.relative_to(root.resolve())
    except ValueError:
        raise ValueError(f"{path} must be inside the repository root {root}") from None


def quota_topology(quota_csv: Path, tenants: set[str] | None = None) -> dict[str, Any]:
    """Whole-node partitions numbered from 0 in tenant UTF-8 byte order."""
    with quota_csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    quotas = {row["tenant"]: (int(row["quota_gpus"]), int(row["quota_nodes"])) for row in rows}
    if len(quotas) != len(rows):
        raise ValueError("The quota table lists a tenant twice")
    if any(gpus != GPUS_PER_NODE * nodes or nodes <= 0 for gpus, nodes in quotas.values()):
        raise ValueError("Each quota must be a positive number of whole nodes")
    if tenants is not None and not tenants <= quotas.keys():
        raise ValueError(f"Tenants missing from the quota table: {sorted(tenants - quotas.keys())}")
    selected = sorted(tenants if tenants is not None else quotas, key=lambda t: t.encode("utf-8"))
    partitions, next_node = [], 0
    for tenant in selected:
        gpus, nodes = quotas[tenant]
        node_ids = list(range(next_node, next_node + nodes))
        partitions.append({"tenant": tenant, "quota_gpus": gpus, "node_ids": node_ids})
        next_node += nodes
    return {"gpus_per_node": GPUS_PER_NODE, "tenants": partitions}


def read_slice(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or ()), list(reader)


def window(path: Path) -> tuple[datetime, datetime]:
    """The submission window recorded in a materialized slice's sidecar."""
    metadata = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    return (
        datetime.fromisoformat(metadata["window_start"]),
        datetime.fromisoformat(metadata["window_end"]),
    )


def milliseconds(span: timedelta) -> int:
    return span.days * 86_400_000 + span.seconds * 1_000 + span.microseconds // 1_000


def read_full_history(path: Path, rows: list[dict[str, str]]) -> dict[int, JobHistory]:
    """The full window's scheduler history, which must list exactly its jobs."""
    histories = history_path(path)
    if not histories.is_file():
        raise ValueError(
            f"The full window needs its scheduler history file {histories.name}; "
            "materialize it with scripts/materialize_helios.py --full"
        )
    history = read_history(histories)
    if set(history) != {int(row["job_id"]) for row in rows}:
        raise ValueError(f"{histories.name} must list exactly the full window's jobs")
    return history


def write_derived(
    source: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
    target: Path,
    rule: str,
    history: dict[int, JobHistory],
) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    histories = history_path(target)
    write_history(histories, {int(row["job_id"]): history[int(row["job_id"])] for row in rows})
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    sidecar = {
        "source": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "rule": rule,
        "row_count": len(rows),
        "inputs_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "history_sha256": hashlib.sha256(histories.read_bytes()).hexdigest(),
    }
    target.with_suffix(".json").write_text(
        json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


def _scalar(value: Any) -> str:
    return yaml.safe_dump([value], default_flow_style=True, width=1_000_000).strip()[1:-1]


def _lines(mapping: dict[str, Any], indent: int) -> list[str]:
    pad, lines = " " * indent, []
    for key, value in mapping.items():
        if isinstance(value, dict):
            lines += [f"{pad}{key}:", *_lines(value, indent + 2)]
        elif isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            lines.append(f"{pad}{key}:")
            for item in value:
                block = _lines(item, indent + 4)
                block[0] = f"{pad}  - {block[0].lstrip()}"
                lines += block
        elif isinstance(value, list):
            lines.append(f"{pad}{key}: [{', '.join(_scalar(v) for v in value)}]")
        else:
            lines.append(f"{pad}{key}: {_scalar(value)}")
    return lines


def render(config: RunConfig) -> str:
    """Block YAML with flow-style node lists; defaults stay explicit, unset extras are left out."""
    document = config.model_dump(mode="json")
    if config.workload == WorkloadConfig():
        del document["workload"]
    elif not config.workload.arrival_shake:
        del document["workload"]["arrival_shake"]
    if config.sweep_sha256 is None:
        del document["sweep_sha256"]
    if config.engine.dispatch == "fifo":
        del document["engine"]["dispatch"]
    if config.engine.deferred_backfill == "blocked":
        del document["engine"]["deferred_backfill"]
    if not config.policy.admission_aware:
        del document["policy"]["admission_aware"]
    ordered = {key: document[key] for key in KEY_ORDER if key in document}
    return "\n".join(_lines(ordered, 0)) + "\n"


def scenario(
    workload: Path, horizon_ms: int, topology: dict[str, Any], settings: dict[str, Any]
) -> RunConfig:
    return RunConfig.model_validate(
        {
            **settings,
            "workload_path": workload.as_posix(),
            "horizon_ms": horizon_ms,
            "topology": topology,
        }
    )


def generate(
    root: Path = ROOT,
    *,
    full: Path = FULL,
    sample: Path = SAMPLE,
    quotas: Path = QUOTAS,
    raw_dir: Path = RAW,
    output: Path = OUTPUT,
) -> dict[str, Path]:
    """Write every scenario and derived slice; return the configuration paths by name."""
    full, sample, quotas, output = (relative(root, p) for p in (full, sample, quotas, output))
    full_fields, full_rows = read_slice(root / full)
    history = read_full_history(root / full, full_rows)
    sample_fields, sample_rows = read_slice(root / sample)
    if full_fields != sample_fields:
        raise ValueError("The full and sample slices must share columns")
    everyone = quota_topology(root / quotas)
    tenants = {partition["tenant"] for partition in everyone["tenants"]}
    if {row["tenant"] for row in full_rows} != tenants:
        raise ValueError("The full window's tenants must match the quota table")
    top = {row["tenant"] for row in sample_rows}
    if len(top) != 5:
        raise ValueError("The two-day sample must hold exactly five tenants")
    top_topology = quota_topology(root / quotas, top)
    top_rows = [row for row in full_rows if row["tenant"] in top]
    kept_rows = [row for row in full_rows if row["state"] != "CANCELLED"]
    ends = recorded_end_times(
        raw_dir if raw_dir.is_absolute() else root / raw_dir,
        {int(row["job_id"]) for row in (*full_rows, *sample_rows)},
    )
    full_begin, _ = window(root / full)
    sample_begin, _ = window(root / sample)

    def horizon(rows: list[dict[str, str]], begin: datetime) -> int:
        """One day past the latest recorded end of these jobs, from the window start."""
        return milliseconds(max(ends[int(row["job_id"])] for row in rows) + TAIL - begin)

    top_full = full.with_name(f"{full.stem}_top5.csv")
    no_cancelled = full.with_name(f"{full.stem}_no_cancelled.csv")
    write_derived(
        root / full,
        full_fields,
        top_rows,
        root / top_full,
        "tenants of the two-day sample",
        history,
    )
    write_derived(
        root / full,
        full_fields,
        kept_rows,
        root / no_cancelled,
        "state is not CANCELLED",
        history,
    )
    scenarios = {
        "venus_full_all15": scenario(full, horizon(full_rows, full_begin), everyone, ANCHOR),
        "venus_full_top5": scenario(top_full, horizon(top_rows, full_begin), top_topology, ANCHOR),
        "venus_full_no_cancelled": scenario(
            no_cancelled, horizon(kept_rows, full_begin), everyone, ANCHOR
        ),
        "venus_top5_2day": scenario(
            sample, horizon(sample_rows, sample_begin), top_topology, FEASIBILITY
        ),
    }
    written = {}
    for name, config in scenarios.items():
        target = root / output / f"{name}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(render(config), encoding="utf-8", newline="\n")
        written[name] = target
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root")
    parser.add_argument("--full-csv", type=Path, default=FULL)
    parser.add_argument("--sample-csv", type=Path, default=SAMPLE)
    parser.add_argument("--quota-csv", type=Path, default=QUOTAS)
    parser.add_argument("--raw-dir", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        written = generate(
            args.root,
            full=args.full_csv,
            sample=args.sample_csv,
            quotas=args.quota_csv,
            raw_dir=args.raw_dir,
            output=args.output,
        )
    except (ValueError, OSError) as error:
        parser.exit(2, f"Scenario generation failed: {error}\n")
    for path in written.values():
        print(path)


if __name__ == "__main__":
    main()
