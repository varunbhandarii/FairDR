"""Machinery shared by FairDR and the greedy-rank baselines.

Throughput-greedy must return exactly FairDR's actions at eta = 0, so the preview, score,
rank, prune, resume order and fallback window exist once, here, and are never copied.
"""

from collections.abc import Mapping, Sequence
from decimal import Decimal

from fairdr.config import FairDRConfig
from fairdr.policies.api import ClusterView, CompletionObservation, JobView

RANK_DIGITS = 24
"""Significant digits kept when ranking scores; ties then break on (tenant bytes, job_id)."""


def projected_reserved_w(
    view: ClusterView,
    selection: Sequence[int],
    *,
    deadline_ms: int,
    exclude_plan_job_ids: Sequence[int] = (),
) -> int:
    """Reserved facility draw at the deadline if every job in ``selection`` were paused.

    Starts from reserved power with all existing plans and wakes, credits no predicted
    completions, and applies the deterministic drain rule while the projection exceeds the
    announced target. The engine's admission guard uses this same function.
    ``exclude_plan_job_ids`` withdraws only the listed existing plans from this preview;
    an explicitly selected job remains selected even when its old plan is excluded.
    Plans with a deadline later than ``deadline_ms`` have no effect on this preview.
    """
    raise NotImplementedError("The shared power preview is not implemented")


def marginal_relief_w(
    view: ClusterView,
    selection: Sequence[int],
    job_id: int,
    *,
    deadline_ms: int,
    exclude_plan_job_ids: Sequence[int] = (),
) -> int:
    """Reduction in projected reserved draw from adding ``job_id`` to ``selection``."""
    raise NotImplementedError("The shared power preview is not implemented")


def greedy_score(
    job: JobView,
    view: ClusterView,
    relief_w: int,
    *,
    weight: Decimal,
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> Decimal:
    """``p_j / (w_i * delta_j + lambda * c_j)``; fallback mode switches to GPU-ms currency."""
    raise NotImplementedError("The shared score is not implemented")


def rank_key(score: Decimal, job: JobView) -> tuple[Decimal, bytes, int]:
    """Descending score at RANK_DIGITS, then tenant UTF-8 bytes, then job_id."""
    raise NotImplementedError("The shared rank is not implemented")


def select_greedy(
    view: ClusterView,
    *,
    target_w: int,
    deadline_ms: int,
    weights: Mapping[str, Decimal],
    candidates: Sequence[int],
    config: FairDRConfig,
    fallback: bool,
) -> tuple[int, ...]:
    """Pick by rescored greedy rank until the projection is compliant, in selection order."""
    raise NotImplementedError("Greedy selection is not implemented")


def prune(
    view: ClusterView, selection: Sequence[int], *, target_w: int, deadline_ms: int
) -> tuple[int, ...]:
    """Drop, in reverse selection order, any victim whose removal stays compliant."""
    raise NotImplementedError("The shared prune is not implemented")


def update_observations(
    window: tuple[CompletionObservation, ...],
    new: Sequence[CompletionObservation],
    *,
    size: int,
) -> tuple[CompletionObservation, ...]:
    """Most recent ``size`` unique completions, ordered by (completed_ms, job_id)."""
    raise NotImplementedError("The observation window is not implemented")


def prediction_fallback(window: tuple[CompletionObservation, ...], config: FairDRConfig) -> bool:
    """True when at least the minimum samples exist and mean relative error exceeds the
    threshold strictly. Recomputed in every callback, never cached across callbacks."""
    raise NotImplementedError("The fallback trigger is not implemented")


def resume_order(view: ClusterView, *, weights: Mapping[str, Decimal]) -> tuple[int, ...]:
    """Eligible PAUSED jobs (no pending plan) by descending tenant weight, then
    (state_enter_ms, tenant bytes, job_id); at equal weights this is the baseline default."""
    raise NotImplementedError("The shared resume order is not implemented")
