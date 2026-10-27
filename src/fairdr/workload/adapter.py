"""Convert materialized Helios slices into immutable simulator JobSpec records."""

import csv
from pathlib import Path

from fairdr.model.inputs import JobSpec
from fairdr.workload.attributes import job_power_permille, tenant_priority


class HeliosSliceAdapter:
    """Load a deterministic Venus slice with optional tenant capacity validation.

    Quotas are supplied by the caller because the sample's topology is not
    encoded in the CSV and the repository's base.yaml is illustrative only.
    """

    def __init__(self, quotas: dict[str, int] | None = None) -> None:
        if quotas is not None and any(v <= 0 for v in quotas.values()):
            raise ValueError("Tenant GPU quotas must be positive")
        self.quotas = dict(quotas) if quotas is not None else None

    def load(self, path: Path, *, root_seed: int) -> tuple[JobSpec, ...]:
        if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
            raise ValueError("root_seed must be a nonnegative integer")
        result: list[JobSpec] = []
        seen: set[int] = set()
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {
                "job_id",
                "tenant",
                "user",
                "submit_ms",
                "service_ms",
                "gpus",
                "recorded_nodes",
                "carry_over",
                "state",
            }
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError("Slice CSV is missing required columns")
            for row_number, row in enumerate(reader, start=2):
                try:
                    job_id = int(row["job_id"])
                    tenant = row["tenant"]
                    submit_ms = int(row["submit_ms"])
                    service_ms = int(row["service_ms"])
                    gpus = int(row["gpus"])
                    recorded_nodes = int(row["recorded_nodes"])
                    if job_id < 0 or submit_ms < 0 or service_ms <= 0 or gpus <= 0:
                        raise ValueError("Invalid job identifiers, times, or GPU count")
                    if recorded_nodes <= 0:
                        raise ValueError("recorded_nodes must be positive")
                    if not tenant:
                        raise ValueError("Empty tenant")
                    if job_id in seen:
                        raise ValueError(f"Duplicate job ID {job_id}")
                    if self.quotas is not None:
                        if tenant not in self.quotas:
                            raise ValueError(f"Unknown tenant {tenant!r}")
                        if gpus > self.quotas[tenant]:
                            raise ValueError(f"Job {job_id} exceeds tenant GPU quota")
                    seen.add(job_id)
                    result.append(
                        JobSpec(
                            job_id=job_id,
                            tenant=tenant,
                            user=row["user"],
                            submit_ms=submit_ms,
                            service_ms=service_ms,
                            predicted_service_ms=service_ms,
                            gpus=gpus,
                            nodes=recorded_nodes,
                            ckpt_interval_ms=None,
                            ckpt_stall_ms=3600,
                            restore_ms=40000 if gpus <= 8 else 60000,
                            active_power_frac_permille=job_power_permille(job_id, root_seed),
                            priority_tier=tenant_priority(tenant, root_seed),
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid slice row {row_number}: {exc}") from exc
        return tuple(result)
