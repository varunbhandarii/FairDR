"""Builders for materialized engine inputs and configured policies."""

from collections.abc import Sequence
from typing import Any

from fairdr.config import RunConfig
from fairdr.core.engine import EngineInputs
from fairdr.model.inputs import CurtailmentEvent, JobSpec, TenantSpec
from fairdr.policies.api import CurtailmentPolicy


def build_engine_inputs(
    config: RunConfig, jobs: Sequence[JobSpec], events: Sequence[CurtailmentEvent]
) -> EngineInputs:
    """Build inputs from configured partitions; use the supplied calendar unchanged."""
    raise NotImplementedError("Engine input construction is not implemented")


def build_policy(
    config: RunConfig, tenants: Sequence[TenantSpec], root_seed: int
) -> CurtailmentPolicy[Any]:
    """Construct a configured policy; fixed-priority tiers use the shared attribute helper."""
    raise NotImplementedError("Policy construction is not implemented")
