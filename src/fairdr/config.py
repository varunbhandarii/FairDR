"""Frozen, portable run configuration with strict physical units."""

from decimal import Decimal
from itertools import product
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    ValidationError,
    ValidationInfo,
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
    "equal-cap",
    "random-victim",
    "themis-style",
    "hypp-no-memory",
    "hypp-daily-reset",
    "hypp-decayed",
    "horizon-planner",
    "horizon-planner-no-forecast",
    "least-debt-first",
    "water-filling",
]
type SchedulerEstimate = Literal["user-history", "recorded", "limit"]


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

    @field_validator("eta", "lambda_per_gpu_ms", "residual_threshold", mode="after")
    @classmethod
    def canonical_decimal(cls, value: Decimal) -> Decimal:
        # Equal values behave identically, so they must hash identically in the run identity:
        # signed zeros and spellings such as 1.0 or 0.250 map to one canonical value.
        return Decimal(0) if value.is_zero() else Decimal(format(value.normalize(), "f"))

    @model_validator(mode="after")
    def validate_window(self) -> Self:
        if self.residual_min_samples > self.residual_window:
            raise ValueError("Residual minimum must fit the observation window")
        return self


class PolicyConfig(FrozenModel):
    """Which curtailment policy runs, with the scoring parameters greedy-rank policies share.

    ``admission_aware`` switches FairDR to its admission-aware variant; other policies
    ignore it. It is off by default and enters the run identity only when on.
    """

    name: PolicyName = "fairdr"
    scoring: FairDRConfig = Field(default_factory=FairDRConfig)
    admission_aware: StrictBool = False


class EngineConfig(FrozenModel):
    """Engine behavior that must be identical under every policy.

    ``deferred_backfill`` decides whether EASY dispatch backfills behind a DEFERRED head
    (cap-deferred, over the power guard or held by a policy): ``"blocked"``, the default,
    stops the tenant's backfill while its head is deferred; ``"reserved"`` gives the head a
    reservation that starts no earlier than its event's end and backfills around it. It
    acts only under EASY dispatch, so ``"reserved"`` with FIFO is rejected.
    """

    resume_ramp_ms: NonnegativeInt = 0
    dispatch: Literal["fifo", "easy"] = "fifo"
    deferred_backfill: Literal["blocked", "reserved"] = "blocked"

    @model_validator(mode="after")
    def validate_deferred_backfill(self) -> Self:
        if self.deferred_backfill == "reserved" and self.dispatch != "easy":
            raise ValueError("deferred_backfill 'reserved' needs dispatch 'easy'")
        return self


PREDICTION_ERROR_LEVELS = tuple(map(Decimal, ("0", "0.1", "0.25", "0.5", "1")))


class WorkloadConfig(FrozenModel):
    """Seeded prediction settings, the dispatcher's estimate rule and arrival shaking. The
    adapter materializes all of them before simulation.

    ``prediction_error`` is the relative RMSE of the log-normal predictions. The heavy-tail
    mixture sets its own two error levels, so it requires ``prediction_error`` 0. Early
    termination replaces the predictions of CANCELLED and FAILED jobs.
    ``scheduler_estimate`` picks the dispatcher's runtime estimate, separate from those
    predictions: the user's recent history, the recorded duration (an oracle) or the 14-day
    limit; see ``fairdr.workload.estimates``.
    ``arrival_shake`` moves about 10 percent of the jobs that arrive inside the window by
    1 to 5 whole minutes either way, drawn from the root seed (stream ``workload.shake``), so
    replicate seeds also sample arrival timing; jobs carried over into the window never
    move. See ``fairdr.workload.shake``. It is off by default and enters the run identity
    only when on.
    """

    prediction_error: NonnegativeDecimal = Decimal(0)
    heavy_tail: StrictBool = False
    early_termination: StrictBool = False
    scheduler_estimate: SchedulerEstimate = "user-history"
    arrival_shake: StrictBool = False

    @field_validator("prediction_error", mode="before")
    @classmethod
    def parse_error(cls, value: object) -> object:
        return FairDRConfig.exact_decimal(value)

    @field_validator("prediction_error")
    @classmethod
    def validate_level(cls, value: Decimal) -> Decimal:
        if value not in PREDICTION_ERROR_LEVELS:
            raise ValueError("Prediction error must be 0, 0.10, 0.25, 0.50 or 1.00")
        return PREDICTION_ERROR_LEVELS[PREDICTION_ERROR_LEVELS.index(value)]

    @model_validator(mode="after")
    def validate_scenario(self) -> Self:
        if self.heavy_tail and self.prediction_error:
            raise ValueError("The heavy-tail mixture sets its own error levels; use 0")
        return self


class AttributionConfig(FrozenModel):
    """Forked attribution settings that change what a run reports.

    ``window_ms`` is a fixed attribution window ``W`` after each event's end, for the
    sensitivity analysis. ``None``, the default, has no fixed length: each event's window
    runs to the next notice or the horizon.
    """

    window_ms: NonnegativeInt | None = None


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
    workload: WorkloadConfig = Field(default_factory=WorkloadConfig)
    attribution: AttributionConfig = Field(default_factory=AttributionConfig)
    sweep_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    events: tuple[EventConfig, ...] = ()
    horizon_ms: PositiveInt = 2_246_400_000

    @property
    def reads_scheduler_history(self) -> bool:
        """Whether dispatch reads estimates derived from the slice's scheduler history file.

        EASY backfill does under every rule: user-history and recorded estimates come from
        it, and even the 14-day limit of a job running at the window start is reduced by
        the elapsed time the file records. FIFO dispatch reads no estimate."""
        return self.engine.dispatch == "easy"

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


type SweepValue = StrictInt | StrictBool | Decimal | str | None


class SweepAxis(FrozenModel):
    """A scalar field and the values to put into it, after validating against the base."""

    path: str
    values: Annotated[tuple[SweepValue, ...], Field(min_length=1)]


def _sweep_field(document: dict[str, Any], path: str) -> tuple[dict[str, Any], str]:
    parts = path.split(".")
    if parts[0] in ("schema_version", "root_seed", "sweep_sha256"):
        raise ValueError(f"Sweep cannot override {path}")
    current = document
    for name in parts[:-1]:
        child = current.get(name)
        if not isinstance(child, dict):
            raise ValueError(f"Unknown scalar sweep path: {path}")
        current = child
    name = parts[-1]
    if name not in current or isinstance(current[name], (dict, list, tuple)):
        raise ValueError(f"Unknown scalar sweep path: {path}")
    return current, name


class SweepConfig(FrozenModel):
    """A validated base, explicit seeds and immutable axes; YAML grid accepts a mapping.

    Loading validates every combination of axis values, so a sweep that loads expands into
    valid runs only. Run seeds come from ``seeds``; the base keeps ``root_seed`` 0.
    """

    base: RunConfig
    seeds: Annotated[tuple[NonnegativeInt, ...], Field(min_length=1)]
    grid: tuple[SweepAxis, ...] = ()

    @field_validator("base")
    @classmethod
    def validate_base(cls, base: RunConfig) -> RunConfig:
        if base.sweep_sha256 is not None:
            raise ValueError("A sweep base cannot be an already expanded run")
        if base.root_seed != 0:
            raise ValueError("List run seeds under seeds; a sweep base keeps root_seed 0")
        return base

    @field_validator("seeds")
    @classmethod
    def validate_seeds(cls, seeds: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(seeds)) != len(seeds):
            raise ValueError("Sweep seeds must be unique")
        return tuple(sorted(seeds))

    @field_validator("grid", mode="before")
    @classmethod
    def parse_grid(cls, value: object) -> object:
        if isinstance(value, dict):
            return tuple({"path": path, "values": values} for path, values in value.items())
        return value

    @field_validator("grid")
    @classmethod
    def validate_grid(
        cls, axes: tuple[SweepAxis, ...], info: ValidationInfo
    ) -> tuple[SweepAxis, ...]:
        base: RunConfig | None = info.data.get("base")
        if base is None:
            return axes
        if len({axis.path for axis in axes}) != len(axes):
            raise ValueError("Sweep axis paths must be unique")
        validated = []
        for axis in sorted(axes, key=lambda value: value.path):
            values = []
            for value in axis.values:
                document = base.model_dump()
                parent, field = _sweep_field(document, axis.path)
                parent[field] = value
                normalized = RunConfig.model_validate(document).model_dump()
                parent, field = _sweep_field(normalized, axis.path)
                values.append(parent[field])
            if len(set(values)) != len(values):
                raise ValueError(f"Sweep values must be unique for {axis.path}")
            validated.append(SweepAxis(path=axis.path, values=tuple(values)))
        return tuple(validated)

    @model_validator(mode="after")
    def validate_combinations(self) -> Self:
        # Seeds only set root_seed, so one seed checks every combination of axis values.
        for combination in product(*(axis.values for axis in self.grid)):
            try:
                RunConfig.model_validate(self._document(self.seeds[0], combination, None))
            except ValidationError as error:
                setting = ", ".join(
                    f"{axis.path}={value}"
                    for axis, value in zip(self.grid, combination, strict=True)
                )
                reason = error.errors()[0]["msg"]
                raise ValueError(f"Invalid sweep combination {setting}: {reason}") from error
        return self

    def _document(
        self, seed: int, combination: tuple[SweepValue, ...], origin: str | None
    ) -> dict[str, Any]:
        document = self.base.model_dump()
        document.update(root_seed=seed, sweep_sha256=origin)
        for axis, value in zip(self.grid, combination, strict=True):
            parent, field = _sweep_field(document, axis.path)
            parent[field] = value
        return document

    def expand(self) -> tuple[RunConfig, ...]:
        """Every run of the sweep, validated, by seed and then by axis values in path order."""
        from fairdr.experiments.identity import sweep_digest

        origin = sweep_digest(self)
        return tuple(
            RunConfig.model_validate(self._document(seed, combination, origin))
            for seed in self.seeds
            for combination in product(*(axis.values for axis in self.grid))
        )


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


def load_sweep(path: Path) -> SweepConfig:
    """Load a sweep using the same safe, duplicate-rejecting YAML parser as runs."""
    document = yaml.load(path.read_text(encoding="utf-8"), Loader=_UniqueKeyLoader)
    return SweepConfig.model_validate(document)
