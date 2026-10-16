"""Versioned canonical identities independent of platform or YAML presentation."""

import hashlib
import json
import re
from dataclasses import dataclass

from fairdr.config import RunConfig


def canonical_config(config: RunConfig) -> bytes:
    return json.dumps(
        config.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


@dataclass(frozen=True, slots=True)
class RunIdentity:
    schema_version: int
    run_id: str
    config_sha256: str
    git_commit: str
    lockfile_sha256: str


def make_run_identity(config: RunConfig, *, git_commit: str, lockfile: bytes) -> RunIdentity:
    """Identify committed code and locked dependencies; input hashes belong in manifests."""
    if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", git_commit) is None:
        raise ValueError("git_commit must be a full lowercase hexadecimal commit ID")
    if not lockfile.strip():
        raise ValueError("The lockfile must not be empty")
    config_sha256 = hashlib.sha256(canonical_config(config)).hexdigest()
    lockfile_sha256 = hashlib.sha256(lockfile).hexdigest()
    payload = json.dumps(
        {
            "schema_version": 1,
            "config_sha256": config_sha256,
            "git_commit": git_commit,
            "lockfile_sha256": lockfile_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return RunIdentity(
        1, hashlib.sha256(payload).hexdigest(), config_sha256, git_commit, lockfile_sha256
    )
