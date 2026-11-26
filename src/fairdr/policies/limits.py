"""Reference selectors for Reprieve's large-eta limit.

Reprieve scores a candidate ``p / (w * A + B)``, where ``w = (1 + D / Dbar) ** eta`` is its
tenant's weight, ``A`` the expected added slowdown (or GPU-time held, in fallback) and
``B`` the checkpoint and restore term. Debt is fixed for the whole selection, so as eta
grows the ranking becomes lexicographic in tenant debt:

- a tenant with zero debt keeps ``w = 1`` at every eta and ranks by ``p / (A + B)``;
- among tenants with positive debt, a lower debt wins against any finite score ratio
  once eta is large enough, and within one debt level the ranking tends to ``p / A``
  because ``B / w`` vanishes;
- a candidate with ``A = 0`` scores ``p / B`` whatever its weight, so it ranks with the
  zero-debt tenants.

For one callback the limit is reached at a finite eta, which depends on the callback's
score ratios and debt ratios and has no bound uniform over callbacks. Within a positive
debt level, equal ``p / A`` goes to the smaller ``B / A``, which is the order of
``p / (w A + B)`` at every finite weight. Reprieve ranks at 24 significant digits, so at
weights so large that ``B / (w A)`` vanishes below that precision its ties fall back to
(tenant bytes, job_id); candidates whose limit scores differ only beyond that precision may
also be ordered differently by the two rules.

``LeastDebtFirst`` (LEX) is that limit, stated directly: Reprieve's greedy loop, prune,
re-prune and resume order with the lexicographic key. It is a least-debt-first rule, not
min-max on the debt after the event. ``WaterFilling`` is the min-max counterpart: it
charges each pick's predicted direct charge to its tenant within the selection and picks
the tenant whose debt after the pick is lowest. Both keep FairDR's ledger and fallback
window, so the same charges reach them as reach FairDR. ``policy.name`` selects them as
``least-debt-first`` and ``water-filling``, with ``policy.scoring`` as their configuration.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, localcontext
from fractions import Fraction

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobState, PausePlanView
from fairdr.policies import common
from fairdr.policies.api import Action, ClusterView, JobView, Pause
from fairdr.policies.fairdr import FairDR, FairDRState

_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))


def score_terms(
    job: JobView,
    view: ClusterView,
    *,
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> tuple[Decimal, Decimal]:
    """``(A, B)`` such that ``common.greedy_score`` is ``p / (weight * A + B)`` exactly.

    The two terms are formed with the same operations, in the same Decimal context, as
    greedy_score's denominator; a test checks the identity for random weights.
    """
    delay, overhead, early = common._estimated_cost(job, view, deadline_ms, fallback=fallback)
    with localcontext(common._CONTEXT):
        cost = Decimal(job.gpus * overhead)
        if fallback:
            assert view.active_event is not None
            hold = max(0, view.active_event.end_ms - deadline_ms) + early
            return Decimal(job.gpus * hold), cost
        if job.predicted_service_ms <= 0:
            raise ValueError("Predicted useful service must be positive")
        delta = Decimal(delay) / Decimal(max(job.predicted_service_ms, config.slowdown_floor_ms))
        if config.queue_aware:
            delta += common._queue_penalty(job, view, delay, deadline_ms, config)
        return delta, config.lambda_per_gpu_ms * cost


def predicted_charge_gpu_ms(
    job: JobView, view: ClusterView, *, deadline_ms: int, fallback: bool
) -> int:
    """The direct charge Reprieve expects a pause to cost: ``gpus * T``, where ``T`` is the
    expected extra delay (event remainder, early pause, stall, restore and lost work).

    A tenant's victims together hold at most its quota, so the quota cap of the ledger
    never binds among them; concurrent deferral charges are not predicted.
    """
    delay, _, _ = common._estimated_cost(job, view, deadline_ms, fallback=fallback)
    return job.gpus * delay


def limit_rank(
    job: JobView,
    view: ClusterView,
    relief_w: int,
    debt: Fraction,
    *,
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> tuple[Fraction, Decimal, Decimal, int, bytes, int]:
    """Ascending key of the eta -> infinity ranking: (debt level, -score, B / A, ties).

    The debt level is the tenant's debt, or zero when the debt or ``A`` is zero. The score
    is ``p / (A + B)`` at level zero and ``p / A`` above it, rounded as Reprieve rounds.
    Above level zero, equal scores go to the smaller ``B / A``: with ``p / A`` equal,
    ``p / (w A + B)`` is larger for the smaller ``B / A`` at every finite weight. At level
    zero that term is 0 and ties go to (tenant bytes, job_id) as in Reprieve.
    """
    if relief_w < 1:
        raise ValueError("Only positive relief is ranked")
    slowdown, overhead = score_terms(
        job, view, deadline_ms=deadline_ms, config=config, fallback=fallback
    )
    level = Fraction(0) if debt == 0 or slowdown == 0 else debt
    with localcontext(common._CONTEXT):
        denominator = slowdown + overhead if level == 0 else slowdown
        score = Decimal("Infinity") if denominator == 0 else Decimal(relief_w) / denominator
    rank, tenant, identifier = common.rank_key(score, job)
    with localcontext(common._CONTEXT):
        ratio = Decimal(0) if level == 0 else overhead / slowdown
    return level, rank, ratio, -relief_w if score.is_infinite() else 0, tenant, identifier


def tenant_debts(state: FairDRState) -> dict[str, Fraction]:
    """Each tenant's ledger debt, ms per quota GPU."""
    return {row.tenant: Fraction(row.charged_gpu_ms, row.quota_gpus) for row in state.debts}


def _candidates(view: ClusterView) -> list[int]:
    planned = {plan.job_id for plan in view.pause_plans}
    return sorted(
        job.job_id for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
    )


def _scoring_view(
    view: ClusterView,
    selected: Sequence[int],
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> ClusterView:
    """As Reprieve scores later picks: earlier picks enter as plans due at the deadline."""
    if not (config.queue_aware and not fallback and selected):
        return view
    event_id = view.active_event.event_id if view.active_event else 0
    plans = tuple(PausePlanView(job_id, event_id, deadline_ms, None) for job_id in selected)
    return replace(view, pause_plans=view.pause_plans + plans)


def least_debt_first_victims(
    view: ClusterView,
    debts: Mapping[str, Fraction],
    *,
    target_w: int,
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> tuple[int, ...]:
    """LEX: Reprieve's rescored greedy loop with the limit key, then FairDR's prune."""
    common._require_int("target_w", target_w)
    projection = common.ReservedProjection(view, deadline_ms)
    jobs = projection.jobs
    candidates = _candidates(view)
    expanded = projection.selected(())
    selected: list[int] = []
    while projection.evaluate(expanded)[0] > target_w:
        order = [job_id for job_id in candidates if job_id not in expanded]
        scoring = _scoring_view(view, selected, deadline_ms, config, fallback)
        best: tuple[tuple[Fraction, Decimal, Decimal, int, bytes, int], int] | None = None
        for job_id, relief in zip(order, projection.reliefs(expanded, order), strict=True):
            if relief <= 0:
                continue
            job = jobs[job_id]
            key = limit_rank(
                job,
                scoring,
                relief,
                debts[job.tenant],
                deadline_ms=deadline_ms,
                config=config,
                fallback=fallback,
            )
            if best is None or key < best[0]:
                best = key, job_id
        if best is None:
            break
        selected.append(best[1])
        expanded.add(best[1])
    return common.prune(
        view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
    )


def water_filling_victims(
    view: ClusterView,
    debts: Mapping[str, Fraction],
    quotas: Mapping[str, int],
    *,
    target_w: int,
    deadline_ms: int,
    config: FairDRConfig,
    fallback: bool,
) -> tuple[int, ...]:
    """Tenant-first min-max on predicted debt, updated within the selection.

    Each step takes every tenant's best candidate by the limit rank at the tenant's
    tentative debt, and picks the one whose tenant has the lowest debt after the pick
    (strict ``<`` over tenants in UTF-8 order, so ties keep the earlier tenant). The pick's
    predicted charge is then added to its tenant's tentative debt. FairDR's prune follows.
    """
    common._require_int("target_w", target_w)
    projection = common.ReservedProjection(view, deadline_ms)
    jobs = projection.jobs
    candidates = _candidates(view)
    tentative = dict(debts)
    expanded = projection.selected(())
    selected: list[int] = []
    while projection.evaluate(expanded)[0] > target_w:
        order = [job_id for job_id in candidates if job_id not in expanded]
        scoring = _scoring_view(view, selected, deadline_ms, config, fallback)
        best_of: dict[str, tuple[tuple[Fraction, Decimal, Decimal, int, bytes, int], int]] = {}
        for job_id, relief in zip(order, projection.reliefs(expanded, order), strict=True):
            if relief <= 0:
                continue
            job = jobs[job_id]
            key = limit_rank(
                job,
                scoring,
                relief,
                tentative[job.tenant],
                deadline_ms=deadline_ms,
                config=config,
                fallback=fallback,
            )
            if job.tenant not in best_of or key < best_of[job.tenant][0]:
                best_of[job.tenant] = key, job_id
        choice: tuple[Fraction, int] | None = None
        for tenant in sorted(best_of, key=lambda name: name.encode("utf-8")):
            job = jobs[best_of[tenant][1]]
            charge = predicted_charge_gpu_ms(
                job, scoring, deadline_ms=deadline_ms, fallback=fallback
            )
            after = tentative[tenant] + Fraction(charge, quotas[tenant])
            if choice is None or after < choice[0]:
                choice = after, job.job_id
        if choice is None:
            break
        after, job_id = choice
        tentative[jobs[job_id].tenant] = after
        selected.append(job_id)
        expanded.add(job_id)
    return common.prune(
        view, selected, target_w=target_w, deadline_ms=deadline_ms, projection=projection
    )


def resume_by_debt(view: ClusterView, debts: Mapping[str, Fraction]) -> tuple[int, ...]:
    """Eligible PAUSED jobs, most indebted tenant first, then (state_enter_ms, tenant
    bytes, job_id): Reprieve's resume order at every eta > 0."""
    planned = {plan.job_id for plan in view.pause_plans}
    eligible = [
        job for job in view.jobs if job.state is JobState.PAUSED and job.job_id not in planned
    ]
    eligible.sort(
        key=lambda job: (
            -debts[job.tenant],
            job.state_enter_ms,
            job.tenant.encode("utf-8"),
            job.job_id,
        )
    )
    return tuple(job.job_id for job in eligible)


@dataclass(frozen=True, slots=True)
class _LedgerPolicy:
    """FairDR's ledger, charge validation and fallback window, with another selector."""

    config: FairDRConfig

    def init_state(self, tenants: Sequence[TenantSpec]) -> FairDRState:
        return FairDR(self.config).init_state(tenants)

    def on_charge(self, charge: DirectCharge, state: FairDRState) -> FairDRState:
        return FairDR(self.config).on_charge(charge, state)

    def _observe(self, view: ClusterView, state: FairDRState) -> FairDRState:
        completions = common.update_observations(
            state.completions, view.new_completions, size=self.config.residual_window
        )
        return replace(
            state,
            completions=completions,
            prediction_fallback=common.prediction_fallback(completions, self.config),
        )

    def _victims(
        self, view: ClusterView, state: FairDRState, target_w: int, deadline_ms: int
    ) -> tuple[int, ...]:
        raise NotImplementedError

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        state = self._observe(view, state)
        view = replace(view, active_event=event, announced_target_w=event.target_w)
        victims = self._victims(view, state, event.target_w, event.start_ms)
        return [Pause(job_id) for job_id in victims], state

    def on_headroom(
        self, view: ClusterView, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        state = self._observe(view, state)
        debts = tenant_debts(state)
        return common.headroom_actions(
            view,
            select=lambda current, target_w, deadline_ms: self._victims(
                current, state, target_w, deadline_ms
            ),
            resume=lambda current: resume_by_debt(current, debts),
        ), state


@dataclass(frozen=True, slots=True)
class LeastDebtFirst(_LedgerPolicy):
    """LEX: Reprieve's selection as eta -> infinity (module docstring)."""

    @property
    def name(self) -> str:
        return "least-debt-first"

    def _victims(
        self, view: ClusterView, state: FairDRState, target_w: int, deadline_ms: int
    ) -> tuple[int, ...]:
        return least_debt_first_victims(
            view,
            tenant_debts(state),
            target_w=target_w,
            deadline_ms=deadline_ms,
            config=self.config,
            fallback=state.prediction_fallback,
        )


@dataclass(frozen=True, slots=True)
class WaterFilling(_LedgerPolicy):
    """Min-max on predicted post-pick debt, updated within the selection."""

    @property
    def name(self) -> str:
        return "water-filling"

    def _victims(
        self, view: ClusterView, state: FairDRState, target_w: int, deadline_ms: int
    ) -> tuple[int, ...]:
        return water_filling_victims(
            view,
            tenant_debts(state),
            {row.tenant: row.quota_gpus for row in state.debts},
            target_w=target_w,
            deadline_ms=deadline_ms,
            config=self.config,
            fallback=state.prediction_fallback,
        )
