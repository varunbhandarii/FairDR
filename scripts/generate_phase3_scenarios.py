"""Generate D31 scenario variants from local materialized workload CSVs.

Example: uv run python scripts/generate_phase3_scenarios.py --full-csv data/interim/venus_full.csv
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import yaml

from fairdr.config import RunConfig

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CONFIG = ROOT / "configs/scenarios/venus_top5_2day.yaml"
OUTPUT = ROOT / "configs/scenarios"
FULL_START = "2020-09-01"
FULL_END = "2020-09-27"
FULL_HORIZON_MS = 26 * 86_400_000


def rows_from_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def derive_topology(rows: list[dict[str, str]], gpus_per_node: int = 8) -> dict:
    """Derive whole-node capacity from max per-tenant recorded GPU concurrency proxy.

    This is an explicit fallback; confirm quotas against the team's official quota table
    before using generated scenarios for scientific results.
    """
    maxima: dict[str, int] = defaultdict(int)
    for row in rows:
        tenant = row["tenant"]
        maxima[tenant] = max(maxima[tenant], int(row["gpus"]))
    next_node = 0
    tenants = []
    for tenant in sorted(maxima):
        nodes = max(1, (maxima[tenant] + gpus_per_node - 1) // gpus_per_node)
        ids = list(range(next_node, next_node + nodes))
        tenants.append({"tenant": tenant, "quota_gpus": nodes * gpus_per_node, "node_ids": ids})
        next_node += nodes
    return {"gpus_per_node": gpus_per_node, "tenants": tenants}


def write_config(path: Path, config: dict) -> None:
    RunConfig.model_validate(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def generate(full_csv: Path, *, quota_yaml: Path | None = None) -> list[Path]:
    if not full_csv.exists():
        raise FileNotFoundError(f"Materialize the full Venus trace first: {full_csv}")
    full = rows_from_csv(full_csv)
    sample = yaml.safe_load(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    if quota_yaml is None:
        raise ValueError("Provide --quota-yaml with the team's approved 15-tenant quota table")
    quotas = yaml.safe_load(quota_yaml.read_text(encoding="utf-8"))
    topology = quotas["topology"] if "topology" in quotas else quotas
    all_tenants = {row["tenant"] for row in full}
    defined = {tenant["tenant"] for tenant in topology["tenants"]}
    if all_tenants != defined:
        raise ValueError(
            f"Quota table mismatch: missing={all_tenants - defined}, extra={defined - all_tenants}"
        )
    if topology["gpus_per_node"] != 8 or len(topology["tenants"]) != 15:
        raise ValueError("Approved full-window topology must have 15 tenants and 8 GPUs/node")
    node_ids = [node for tenant in topology["tenants"] for node in tenant["node_ids"]]
    if len(node_ids) != 135 or sorted(node_ids) != list(range(135)):
        raise ValueError("Approved full-window topology must have exactly nodes 0..134")
    if any(tenant["quota_gpus"] != 8 * len(tenant["node_ids"]) for tenant in topology["tenants"]):
        raise ValueError("Tenant GPU quotas must equal eight times their node counts")
    top5 = {tenant["tenant"] for tenant in sample["topology"]["tenants"]}
    variants = [
        ("venus_full_all15", full_csv, full, topology),
        (
            "venus_full_top5",
            ROOT / "data/interim/venus_full_top5.csv",
            [row for row in full if row["tenant"] in top5],
            {
                "gpus_per_node": topology["gpus_per_node"],
                "tenants": [t for t in topology["tenants"] if t["tenant"] in top5],
            },
        ),
        (
            "venus_full_no_cancelled",
            ROOT / "data/interim/venus_full_no_cancelled.csv",
            [row for row in full if row["state"].upper() != "CANCELLED"],
            topology,
        ),
    ]
    result = []
    for name, workload, rows, selected_topology in variants:
        if workload != full_csv:
            workload.parent.mkdir(parents=True, exist_ok=True)
            with workload.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=full[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
        cfg = dict(sample)
        cfg.update(
            workload_path=workload.relative_to(ROOT).as_posix(),
            horizon_ms=FULL_HORIZON_MS,
            topology=selected_topology,
            events=[],
        )
        target = OUTPUT / f"{name}.yaml"
        write_config(target, cfg)
        result.append(target)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-csv", type=Path, default=ROOT / "data/interim/venus_full.csv")
    parser.add_argument("--quota-yaml", type=Path, required=True)
    args = parser.parse_args()
    for path in generate(args.full_csv.resolve(), quota_yaml=args.quota_yaml):
        print(path)


if __name__ == "__main__":
    main()
