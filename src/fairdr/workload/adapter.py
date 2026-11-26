"""Convert materialized Helios slices into immutable simulator JobSpec records."""

import csv
from pathlib import Path

from fairdr.config import CheckpointConfig, RunConfig, WorkloadConfig
from fairdr.model.inputs import JobSpec
from fairdr.workload.api import FIRST_NEW_ARRIVAL_MS
from fairdr.workload.attributes import (
    job_power_permille,
    scenario_predicted_service_ms,
    tenant_priority,
)
from fairdr.workload.estimates import (
    JobHistory,
    history_path,
    read_history,
    scheduler_estimate_ms,
)
from fairdr.workload.shake import shaken_submit_ms


class HeliosSliceAdapter:
    """Load a deterministic Venus slice with optional tenant capacity validation.

    Quotas are supplied by the caller because the sample's topology is not encoded in the
    CSV. Checkpoint interval, stall and restore come from the run configuration; without
    one, periodic checkpoints are off and the configuration defaults apply. Predictions
    follow ``workload``; build a run's adapter with ``for_config`` so that they match the
    run's configuration.

    The dispatcher's runtime estimates follow ``workload.scheduler_estimate`` and need the
    history file the materializer writes beside the slice. A slice without that file
    leaves every estimate ``None``, which the dispatcher reads as the 14-day limit.

    With ``workload.arrival_shake`` the jobs that arrive inside the window get their shaken
    submit times (``fairdr.workload.shake``), clamped below ``horizon_ms``, which is then
    required. Everything else a job carries, including its runtime estimate, is keyed by
    job ID and unchanged: the history file is the recorded one, read at the recorded submit
    time, and is not recomputed for the shaken times. Jobs keep the slice's row order;
    ``build_engine_inputs`` orders them by (submit time, job ID), so shaken jobs dispatch in
    the order of their new submit times exactly as unshaken ones do.
    """

    def __init__(
        self,
        quotas: dict[str, int] | None = None,
        checkpoint: CheckpointConfig | None = None,
        workload: WorkloadConfig | None = None,
        *,
        require_history: bool = False,
        horizon_ms: int | None = None,
    ) -> None:
        if quotas is not None and any(v <= 0 for v in quotas.values()):
            raise ValueError("Tenant GPU quotas must be positive")
        if horizon_ms is not None and (
            isinstance(horizon_ms, bool) or not isinstance(horizon_ms, int) or horizon_ms <= 0
        ):
            raise ValueError("horizon_ms must be a positive integer")
        self.workload = workload if workload is not None else WorkloadConfig()
        if self.workload.arrival_shake and horizon_ms is None:
            raise ValueError("Arrival shaking needs the run horizon")
        self.horizon_ms = horizon_ms
        self.require_history = require_history
        self.quotas = dict(quotas) if quotas is not None else None
        self.checkpoint = (
            checkpoint if checkpoint is not None else CheckpointConfig(interval_ms=None)
        )

    @classmethod
    def for_config(cls, config: RunConfig) -> "HeliosSliceAdapter":
        """The adapter for one run: its quotas, checkpoint defaults, workload scenario and
        horizon."""
        quotas = {tenant.tenant: tenant.quota_gpus for tenant in config.topology.tenants}
        return cls(
            quotas,
            config.checkpoint,
            config.workload,
            require_history=config.reads_scheduler_history,
            horizon_ms=config.horizon_ms,
        )

    def load(self, path: Path, *, root_seed: int) -> tuple[JobSpec, ...]:
        if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
            raise ValueError("root_seed must be a nonnegative integer")
        result: list[JobSpec] = []
        seen: set[int] = set()
        histories = history_path(path)
        if self.require_history and not histories.is_file():
            raise ValueError(
                f"EASY dispatch with {self.workload.scheduler_estimate} estimates needs the "
                f"scheduler history file {histories.name} beside the slice"
            )
        history = read_history(histories) if histories.is_file() else None
        shake_horizon_ms = self.horizon_ms if self.workload.arrival_shake else None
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
                    carry_over = row["carry_over"].strip().lower()
                    if carry_over not in {"true", "false"}:
                        raise ValueError("carry_over must be true or false")
                    if carry_over == "true" and submit_ms not in (0, 1):
                        raise ValueError("Carry-over jobs enter at 0 ms (running) or 1 ms (queued)")
                    if carry_over == "false" and submit_ms < FIRST_NEW_ARRIVAL_MS:
                        raise ValueError("New jobs must arrive at or after 1,000 ms")
                    if self.quotas is not None:
                        if tenant not in self.quotas:
                            raise ValueError(f"Unknown tenant {tenant!r}")
                        if gpus > self.quotas[tenant]:
                            raise ValueError(f"Job {job_id} exceeds tenant GPU quota")
                    seen.add(job_id)
                    estimate = (
                        None
                        if history is None
                        else self._estimate(history, job_id, service_ms, carry_over, submit_ms)
                    )
                    if shake_horizon_ms is not None:
                        submit_ms = shaken_submit_ms(job_id, submit_ms, root_seed, shake_horizon_ms)
                    result.append(
                        JobSpec(
                            job_id=job_id,
                            tenant=tenant,
                            user=row["user"],
                            submit_ms=submit_ms,
                            service_ms=service_ms,
                            predicted_service_ms=scenario_predicted_service_ms(
                                job_id,
                                service_ms,
                                root_seed,
                                self.workload,
                                row["state"],
                            ),
                            gpus=gpus,
                            nodes=recorded_nodes,
                            ckpt_interval_ms=self.checkpoint.interval_ms,
                            ckpt_stall_ms=self.checkpoint.stall_ms,
                            restore_ms=(
                                self.checkpoint.restore_small_ms
                                if gpus <= 8
                                else self.checkpoint.restore_large_ms
                            ),
                            active_power_frac_permille=job_power_permille(job_id, root_seed),
                            priority_tier=tenant_priority(tenant, root_seed),
                            scheduler_estimate_ms=estimate,
                        )
                    )
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid slice row {row_number}: {exc}") from exc
        if history is not None and set(history) != seen:
            raise ValueError("The history file must list exactly the slice's jobs")
        return tuple(result)

    def _estimate(
        self,
        history: dict[int, JobHistory],
        job_id: int,
        service_ms: int,
        carry_over: str,
        submit_ms: int,
    ) -> int:
        entry = history.get(job_id)
        if entry is None:
            raise ValueError(f"Job {job_id} is missing from the history file")
        running = carry_over == "true" and submit_ms == 0
        if (entry.elapsed_ms > 0) != running:
            raise ValueError("Exactly the jobs running at the window start have elapsed time")
        return scheduler_estimate_ms(
            self.workload.scheduler_estimate,
            service_ms=service_ms,
            elapsed_ms=entry.elapsed_ms,
            user_history_ms=entry.user_history_ms,
        )
