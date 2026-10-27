"""Frozen, portable run configuration with strict physical units."""

from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

type NonnegativeInt = Annotated[StrictInt, Field(ge=0)]
type PositiveInt = Annotated[StrictInt, Field(gt=0)]
type NonnegativeDecimal = Annotated[Decimal, Field(ge=0, allow_inf_nan=False)]
type PositiveDecimal = Annotated[Decimal, Field(gt=0, allow_inf_nan=False)]
type PolicyName = Literal[
    "fairdr",
    "throughput-greedy",
    "per-event-proportional",
    "hypp-cumulative-watts",
    "astraea-style",
    "fixed-priority",
    "round-robin-burden",
]


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


class TenantConfig(FrozenModel):
    tenant: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]+$")]
    quota_gpus: PositiveInt
    node_ids: tuple[NonnegativeInt, ...]

    @field_validator("node_ids")
    @classmethod
    def validate_node_order(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(left >= right for left, right in zip(value, value[1:], strict=False)):
            raise ValueError("List node IDs once each, in increasing order")
        return value


class TopologyConfig(FrozenModel):
    gpus_per_node: PositiveInt = 8
    tenants: tuple[TenantConfig, ...]

    @model_validator(mode="after")
    def validate_partitions(self) -> Self:
        if not self.tenants:
            raise ValueError("At least one tenant is required")
        names = [tenant.tenant for tenant in self.tenants]
        nodes = [node for tenant in self.tenants for node in tenant.node_ids]
        if len(set(names)) != len(names) or len(set(nodes)) != len(nodes):
            raise ValueError("Tenant names and node IDs must be unique")
        for tenant in self.tenants:
            if tenant.quota_gpus != len(tenant.node_ids) * self.gpus_per_node:
                raise ValueError("Each quota must equal its whole-node partition capacity")
        return self


class PowerConfig(FrozenModel):
    """Node and idle draws. Active draw is per job: TDP times its active-power permille."""

    gpu_tdp_w: PositiveInt = 300
    bare_idle_w: NonnegativeInt = 30
    allocated_idle_w: NonnegativeInt = 60
    host_w: NonnegativeInt = 560
    waking_node_w: NonnegativeInt = 800
    wake_ms: NonnegativeInt = 300_000
    drain_empty_nodes: StrictBool = True

    @model_validator(mode="after")
    def validate_draws(self) -> Self:
        if not (self.bare_idle_w <= self.allocated_idle_w <= self.gpu_tdp_w):
            raise ValueError("Require bare idle <= allocated idle <= TDP")
        return self


class CheckpointConfig(FrozenModel):
    """Defaults the workload adapter writes into each JobSpec; the engine reads JobSpec only.

    The 40 s and 60 s restore values are Lucid's combined checkpoint-plus-restart estimate
    for jobs of up to 8 GPUs and above, so they already include one checkpoint write.
    """

    interval_ms: PositiveInt | None = 1_800_000
    stall_ms: NonnegativeInt = 3_600
    restore_small_ms: NonnegativeInt = 40_000
    restore_large_ms: NonnegativeInt = 60_000


class FairDRConfig(FrozenModel):
    """Scoring parameters shared by FairDR and the greedy-rank baselines.

    Values are exact decimals parsed from their written form, so ranking never depends on
    binary floating point. Eta is ignored by every policy except FairDR.
    """

    eta: NonnegativeDecimal = Decimal("1")
    lambda_per_gpu_ms: NonnegativeDecimal = Decimal("0.000001")
    slowdown_floor_ms: PositiveInt = 10_000
    residual_window: PositiveInt = 32
    residual_min_samples: PositiveInt = 8
    residual_threshold: PositiveDecimal = Decimal("0.25")
    queue_aware: StrictBool = False

    @field_validator("eta", "lambda_per_gpu_ms", "residual_threshold", mode="before")
    @classmethod
    def exact_decimal(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("Booleans are not numbers here")
        if isinstance(value, float):
            return Decimal(repr(value))
        return value

    @field_validator("eta", "lambda_per_gpu_ms", mode="after")
    @classmethod
    def unsigned_zero(cls, value: Decimal) -> Decimal:
        # Signed zeros behave identically, so they must hash identically in the run identity.
        return Decimal(0) if value.is_zero() else value

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.residual_min_samples > self.residual_window:
            raise ValueError("Residual minimum must fit the observation window")
        return self


class PolicyConfig(FrozenModel):
    """Which curtailment policy runs, with the scoring parameters greedy-rank policies share."""

    name: PolicyName = "fairdr"
    scoring: FairDRConfig = Field(default_factory=FairDRConfig)


class EngineConfig(FrozenModel):
    """Engine behavior that must be identical under every policy."""

    resume_ramp_ms: NonnegativeInt = 0


class EventConfig(FrozenModel):
    event_id: NonnegativeInt
    notice_ms: NonnegativeInt
    start_ms: NonnegativeInt
    end_ms: PositiveInt
    target_w: NonnegativeInt

    @model_validator(mode="after")
    def validate_times(self) -> Self:
        if not self.notice_ms <= self.start_ms < self.end_ms:
            raise ValueError("Require notice_ms <= start_ms < end_ms")
        return self


class RunConfig(FrozenModel):
    schema_version: Literal[1] = 1
    root_seed: NonnegativeInt = 0
    workload_path: str = "data/interim/jobs.csv"
    topology: TopologyConfig
    power: PowerConfig = Field(default_factory=PowerConfig)
    checkpoint: CheckpointConfig = Field(default_factory=CheckpointConfig)
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    engine: EngineConfig = Field(default_factory=EngineConfig)
    events: tuple[EventConfig, ...] = ()
    horizon_ms: PositiveInt = 2_246_400_000

    @field_validator("workload_path")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if not value or path.is_absolute() or ".." in path.parts or "\\" in value or ":" in value:
            raise ValueError("Use a relative POSIX workload path without parent traversal")
        if str(path) == ".":
            raise ValueError("Workload path must name a file")
        return str(path)

    @model_validator(mode="after")
    def validate_calendar(self) -> Self:
        ordered = sorted(self.events, key=lambda event: (event.notice_ms, event.event_id))
        if len({event.event_id for event in ordered}) != len(ordered):
            raise ValueError("Event IDs must be unique")
        if any(
            right.notice_ms < left.end_ms for left, right in zip(ordered, ordered[1:], strict=False)
        ):
            raise ValueError("Event notice-to-end intervals must not overlap")
        if any(event.end_ms >= self.horizon_ms for event in ordered):
            raise ValueError("Events must end before the run horizon")
        return self


class _UniqueKeyLoader(yaml.SafeLoader):
    """Reject ambiguous mappings instead of silently retaining their last key."""


def _unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    loader.flatten_mapping(node)
    result: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        result[key] = loader.construct_object(value_node)
    return result


_UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


def load_config(path: Path) -> RunConfig:
    """Load one complete YAML configuration; no implicit merging or environment reads."""
    document = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    return RunConfig.model_validate(document)
