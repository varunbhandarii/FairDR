"""Typed result boundary; normalization and attribution await their owner."""

from dataclasses import dataclass
from typing import Protocol

from fairdr.model.records import DirectCharge, TransitionRecord


@dataclass(frozen=True, slots=True)
class TenantMetrics:
    tenant: str
    direct_gpu_ms: int
    mean_bounded_slowdown: float
    attributed_slowdown: float | None


class MetricsCalculator(Protocol):
    def summarize(
        self, transitions: tuple[TransitionRecord, ...], charges: tuple[DirectCharge, ...]
    ) -> tuple[TenantMetrics, ...]: ...
