"""Identity-keyed randomness, encoding ``fairdr-rng-v1``.

Every random value is a pure function of ``(root_seed, stream_name, entity_id, draw_index)``.
There is no shared sequential generator, so adding or reordering one consumer never changes
another consumer's values. The engine draws nothing; inputs are materialized before time zero.
"""

import hashlib
import re
from dataclasses import dataclass

import numpy as np

ENCODING_VERSION = "fairdr-rng-v1"
BIT_GENERATOR = "PCG64"

_STREAM_NAME = re.compile(r"[a-z][a-z0-9_.]*")
_ENTITY_ID = re.compile(r"[A-Za-z0-9_.:-]+")


def _require_nonnegative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")


@dataclass(frozen=True, slots=True)
class DrawKey:
    root_seed: int
    stream_name: str
    entity_id: str
    draw_index: int = 0

    def __post_init__(self) -> None:
        _require_nonnegative_int("root_seed", self.root_seed)
        _require_nonnegative_int("draw_index", self.draw_index)
        if not isinstance(self.stream_name, str) or not _STREAM_NAME.fullmatch(self.stream_name):
            raise ValueError(f"Invalid stream name {self.stream_name!r}")
        if not isinstance(self.entity_id, str) or not _ENTITY_ID.fullmatch(self.entity_id):
            raise ValueError(f"Invalid entity ID {self.entity_id!r}")


def job_entity_id(source_cluster: str, job_id: int) -> str:
    """Entity ID for a trace job, for example ``venus:12345``."""
    _require_nonnegative_int("job_id", job_id)
    return f"{source_cluster.lower()}:{job_id}"


def key_bytes(key: DrawKey) -> bytes:
    fields = (ENCODING_VERSION, key.root_seed, key.stream_name, key.entity_id, key.draw_index)
    return "|".join(str(field) for field in fields).encode("utf-8")


def key_digest(key: DrawKey) -> bytes:
    """SHA-256 of the encoded key; the basis of every derived value."""
    return hashlib.sha256(key_bytes(key)).digest()


def derive_seed(key: DrawKey) -> int:
    """The full digest as a 256-bit big-endian integer."""
    return int.from_bytes(key_digest(key), "big")


def uniform_int(key: DrawKey, lo: int, hi: int) -> int:
    """Integer in ``[lo, hi]`` from the first 8 digest bytes; platform-independent."""
    if isinstance(lo, bool) or isinstance(hi, bool) or not lo <= hi:
        raise ValueError(f"Require integer bounds lo <= hi, got {lo!r}, {hi!r}")
    return lo + int.from_bytes(key_digest(key)[:8], "big") % (hi - lo + 1)


def generator(key: DrawKey) -> np.random.Generator:
    """A generator for continuous distributions; stable for a pinned NumPy version."""
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(derive_seed(key))))
