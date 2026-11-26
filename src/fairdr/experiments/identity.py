"""Versioned canonical identities independent of platform or YAML presentation."""

import hashlib
import json
import re
from dataclasses import dataclass

from fairdr.config import AttributionConfig, RunConfig, SweepConfig, WorkloadConfig

_SHA256 = re.compile(r"[0-9a-f]{64}")


def canonical_config(config: RunConfig) -> bytes:
    """Tenants sort by name and events by ID, so listing order never changes identity.

    Strict FIFO dispatch never reads the scheduler estimates, so under FIFO the estimate
    rule (and the default dispatch) stays out of the identity, and runs that differ only in
    it are one run. EASY backfill reads the estimates, so its identity keeps the rule.

    The attribution window enters the identity whenever it is set and the run has events:
    the default (to the next notice or the horizon) stays out, so existing identities keep
    their value, and without events no window exists. Admission-aware FairDR and arrival
    shaking are off by default and enter the identity only when on, for the same reason.

    Backfill behind deferred heads (``engine.deferred_backfill``) enters only when it is
    ``"reserved"`` and the run has events: the default stays out, so existing identities
    keep their value, and without events no head is ever deferred, so an event-free run is
    the same run under either setting (the engine gives it the same digest).
    """
    document = config.model_dump(mode="json")
    if not config.workload.arrival_shake:
        document["workload"].pop("arrival_shake")
    if config.engine.deferred_backfill == "blocked" or not config.events:
        document["engine"].pop("deferred_backfill")
    if config.engine.dispatch == "fifo":
        document["engine"].pop("dispatch")
        document["workload"].pop("scheduler_estimate")
        unused = WorkloadConfig().scheduler_estimate
        if config.workload.model_copy(update={"scheduler_estimate": unused}) == WorkloadConfig():
            document.pop("workload")
    if config.attribution == AttributionConfig() or not config.events:
        document.pop("attribution")
    if not config.policy.admission_aware:
        document["policy"].pop("admission_aware")
    if config.sweep_sha256 is None:
        document.pop("sweep_sha256")
    document["topology"]["tenants"].sort(key=lambda tenant: tenant["tenant"])
    document["events"].sort(key=lambda event: event["event_id"])
    return json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sweep_digest(sweep: SweepConfig) -> str:
    """Identify the normalized plan, independent of seed, axis and value listing order."""
    base = json.loads(canonical_config(sweep.base))
    if sweep.base.attribution != AttributionConfig():
        # A sweep base usually has no events of its own, but its window applies to every run.
        base["attribution"] = sweep.base.attribution.model_dump(mode="json")
    if sweep.base.engine.deferred_backfill != "blocked":
        # Likewise its backfill behind deferred heads applies to every run with events.
        base["engine"]["deferred_backfill"] = sweep.base.engine.deferred_backfill
    payload = {
        "schema_version": 1,
        "base": base,
        "seeds": sweep.seeds,
        "grid": [
            {
                "path": axis.path,
                "values": sorted(axis.model_dump(mode="json")["values"], key=json.dumps),
            }
            for axis in sweep.grid
        ],
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class RunIdentity:
    schema_version: int
    run_id: str
    config_sha256: str
    git_commit: str
    lockfile_sha256: str
    inputs_sha256: str
    history_sha256: str | None = None


def make_run_identity(
    config: RunConfig,
    *,
    git_commit: str,
    lockfile: bytes,
    inputs_sha256: str,
    history_sha256: str | None = None,
) -> RunIdentity:
    """Identify the configuration, committed code, locked dependencies and materialized inputs.

    ``history_sha256`` is the scheduler history file's hash. It is required exactly when
    dispatch reads the estimates derived from it, and enters the run ID only then, so every
    other run keeps its identity."""
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", git_commit) is None:
        raise ValueError("git_commit must be a full lowercase hexadecimal commit ID")
    if not lockfile.strip():
        raise ValueError("The lockfile must not be empty")
    if _SHA256.fullmatch(inputs_sha256) is None:
        raise ValueError("inputs_sha256 must be a lowercase hexadecimal SHA-256")
    if config.reads_scheduler_history != (history_sha256 is not None):
        raise ValueError(
            "history_sha256 is required exactly when dispatch reads the scheduler history"
        )
    if history_sha256 is not None and _SHA256.fullmatch(history_sha256) is None:
        raise ValueError("history_sha256 must be a lowercase hexadecimal SHA-256")
    config_sha256 = hashlib.sha256(canonical_config(config)).hexdigest()
    lockfile_sha256 = hashlib.sha256(lockfile).hexdigest()
    document = {
        "schema_version": 1,
        "config_sha256": config_sha256,
        "git_commit": git_commit,
        "lockfile_sha256": lockfile_sha256,
        "inputs_sha256": inputs_sha256,
    }
    if history_sha256 is not None:
        document["history_sha256"] = history_sha256
    payload = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return RunIdentity(
        1,
        hashlib.sha256(payload).hexdigest(),
        config_sha256,
        git_commit,
        lockfile_sha256,
        inputs_sha256,
        history_sha256,
    )
