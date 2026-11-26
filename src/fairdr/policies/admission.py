"""Admission-aware Reprieve: who gets the power that frees up during a cap.

``AdmissionAwareFairDR`` is FairDR with this selection; the runner builds it instead of
FairDR when ``policy.admission_aware`` is on. With the flag off nothing here runs, and plain
FairDR (and its digests) are unchanged.

While a cap is active and Reprieve has nothing to shed, the engine hands freed
power first to pending resumes and then to queue heads in tenant order, and EASY never
backfills behind a cap-deferred head (under the default ``engine.deferred_backfill``;
with ``"reserved"`` it does, which this rule does not model). Reprieve priced each
victim's pause for the whole event at notice, but a deferred head and the queue behind it
were priced by no one. So, with the flag on, during a cap:

1. if a cap-deferred head cannot be admitted, Reprieve may pause further jobs to admit it,
   ranked by its own score and only when the waiting it ends outweighs their penalty;
2. power is reserved for cap-deferred heads, in the dispatcher's order, before resumes;
3. a resume is requested only if it can be admitted now, so no request lingers and takes
   power from a head later in the cap.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext

from fairdr.config import FairDRConfig
from fairdr.model.records import JobState, NodeState
from fairdr.policies import common
from fairdr.policies.api import Action, ClusterView, JobView, Pause, Resume
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.policies.limits import score_terms

_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))
_WAITING = frozenset((JobState.QUEUED, JobState.DEFERRED))

type Slots = frozenset[tuple[int, int]]


def placement(
    view: ClusterView,
    job: JobView,
    freed: frozenset[int] = frozenset(),
    taken: Slots = frozenset(),
) -> tuple[tuple[int, int], ...] | None:
    """The dispatcher's gang placement on the tenant's ON nodes: best fit (fewest free
    slots, then lowest node ID) for at most one node, otherwise whole free nodes in node-ID
    order and a best-fit remainder. Slots of ``freed`` jobs count as free and ``taken``
    slots as occupied."""
    candidates: list[tuple[int, list[int]]] = []
    for node in sorted(view.nodes, key=lambda entry: entry.node_id):
        if node.tenant != job.tenant or node.state is not NodeState.ON:
            continue
        free = [
            slot
            for slot, (owner, reserved) in enumerate(
                zip(node.slot_job_ids, node.slot_reserved_for, strict=True)
            )
            if (owner is None or owner in freed)
            and reserved in (None, job.job_id)
            and (node.node_id, slot) not in taken
        ]
        candidates.append((node.node_id, free))
    if not candidates:
        return None
    width = len(view.nodes[0].slot_job_ids)
    if job.gpus <= width:
        fitting = [entry for entry in candidates if len(entry[1]) >= job.gpus]
        if not fitting:
            return None
        node_id, free = min(fitting, key=lambda entry: (len(entry[1]), entry[0]))
        return tuple((node_id, slot) for slot in free[: job.gpus])
    whole, remainder = divmod(job.gpus, width)
    full = [entry for entry in candidates if len(entry[1]) == width]
    if len(full) < whole:
        return None
    chosen = full[:whole]
    used = {node_id for node_id, _ in chosen}
    result = [(node_id, slot) for node_id, free in chosen for slot in free]
    if remainder:
        fitting = [
            entry for entry in candidates if entry[0] not in used and len(entry[1]) >= remainder
        ]
        if not fitting:
            return None
        node_id, free = min(fitting, key=lambda entry: (len(entry[1]), entry[0]))
        result.extend((node_id, slot) for slot in free[:remainder])
    return tuple(sorted(result))


def waiting_value(
    view: ClusterView, tenant: str, weight: Decimal, config: FairDRConfig, fallback: bool
) -> Decimal:
    """What admitting a tenant's deferred head is worth: ``w`` times, over the tenant's
    waiting jobs, ``(end - now) / max(predicted, floor)``, the slowdown each accrues by
    waiting out the cap behind the head; ``w * gpus * (end - now)`` each in fallback."""
    event = view.active_event
    assert event is not None
    remaining = event.end_ms - view.now_ms
    total = Decimal(0)
    with localcontext(common._CONTEXT):
        for job in view.jobs:
            if job.tenant != tenant or job.state not in _WAITING:
                continue
            if fallback:
                total += Decimal(job.gpus * remaining)
            else:
                total += Decimal(remaining) / Decimal(
                    max(job.predicted_service_ms, config.slowdown_floor_ms)
                )
        return weight * total


def pause_penalty(
    job: JobView, view: ClusterView, weight: Decimal, config: FairDRConfig, fallback: bool
) -> Decimal:
    """Reprieve's penalty ``w * A + B`` for pausing ``job`` now, rollback included."""
    slowdown, overhead = score_terms(
        job, view, deadline_ms=view.now_ms, config=config, fallback=fallback
    )
    with localcontext(common._CONTEXT):
        return weight * slowdown + overhead


def _deferred_heads(view: ClusterView) -> list[JobView]:
    """Each tenant's FIFO head when it is cap-deferred, in the dispatcher's tenant order."""
    heads: dict[str, JobView] = {}
    for job in view.jobs:
        if job.state in _WAITING:
            prior = heads.get(job.tenant)
            if prior is None or (job.submit_ms, job.job_id) < (prior.submit_ms, prior.job_id):
                heads[job.tenant] = job
    return [
        heads[tenant]
        for tenant in sorted(heads, key=lambda name: name.encode("utf-8"))
        if heads[tenant].state is JobState.DEFERRED
    ]


class _Ledger:
    """Power and slots granted in the order the dispatcher will use them this pass."""

    def __init__(self, view: ClusterView, selection: Sequence[int], cap: int) -> None:
        self.view = view
        self.selection = tuple(selection)
        self.freed = frozenset(selection)
        self.cap = cap
        projection = common.ReservedProjection(view, view.now_ms)
        self.base = projection.projected(self.selection)
        self.used = self.base
        self.taken: set[tuple[int, int]] = set()

    def grant(self, job: JobView) -> bool:
        where = placement(self.view, job, self.freed, frozenset(self.taken))
        if where is None:
            return False
        total = common.projected_admission_w(
            self.view, job.job_id, where, deadline_ms=self.view.now_ms, selection=self.selection
        )
        if self.used + total - self.base > self.cap:
            return False
        self.used += total - self.base
        self.taken.update(where)
        return True


def admission_actions(
    view: ClusterView,
    resumes: Sequence[int],
    *,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> list[Action] | None:
    """The callback's actions with admission awareness, or None to keep Reprieve's own.

    ``resumes`` is Reprieve's resume order for this view. Applies only while a cap is
    active, there is something to shed nowhere (the caller checked), and some tenant's head
    is cap-deferred.
    """
    event, cap = view.active_event, view.cap_w
    if event is None or cap is None or not event.start_ms <= view.now_ms < event.end_ms:
        return None
    heads = _deferred_heads(view)
    if not heads:
        return None
    victims = _victims_for_a_head(
        view, heads, cap, weights=weights, config=config, fallback=fallback
    )
    ledger = _Ledger(view, victims, cap)
    for head in heads:
        ledger.grant(head)
    jobs = {job.job_id: job for job in view.jobs}
    granted = [job_id for job_id in resumes if ledger.grant(jobs[job_id])]
    return [*(Pause(job_id) for job_id in victims), *(Resume(job_id) for job_id in granted)]


def _victims_for_a_head(
    view: ClusterView,
    heads: Sequence[JobView],
    cap: int,
    *,
    weights: Mapping[str, Decimal],
    config: FairDRConfig,
    fallback: bool,
) -> tuple[int, ...]:
    """Jobs to pause so that one more deferred head is admitted, or none.

    Tenants are tried in descending weight (then UTF-8 order). A head counts as admitted
    when it and every deferred head the dispatcher reaches before it fit together. Victims
    are allocated jobs without a plan, of the head's tenant or of a tenant with no waiting
    job, added by Reprieve's score until the heads fit and then pruned in reverse; they are
    paused only if the waiting value of the admitted heads exceeds their penalties.
    """
    if _all_fit(view, heads, (), cap):
        return ()
    jobs = {job.job_id: job for job in view.jobs}
    waiting = {job.tenant for job in view.jobs if job.state in _WAITING}
    planned = {plan.job_id for plan in view.pause_plans}
    projection = common.ReservedProjection(view, view.now_ms)
    for head in sorted(heads, key=lambda job: (-weights[job.tenant], job.tenant.encode("utf-8"))):
        targets = list(heads[: heads.index(head) + 1])
        if _all_fit(view, targets, (), cap):
            continue
        eligible = sorted(
            job.job_id
            for job in view.jobs
            if job.state in _ALLOCATED
            and job.job_id not in planned
            and (job.tenant == head.tenant or job.tenant not in waiting)
        )
        selected: list[int] = []
        while not _all_fit(view, targets, selected, cap):
            expanded = projection.selected(selected)
            remaining = [job_id for job_id in eligible if job_id not in expanded]
            best: tuple[tuple[Decimal, bytes, int], int] | None = None
            for job_id, relief in zip(
                remaining, projection.reliefs(expanded, remaining), strict=True
            ):
                if relief <= 0:
                    continue
                job = jobs[job_id]
                score = common.greedy_score(
                    job,
                    view,
                    relief,
                    weight=weights[job.tenant],
                    deadline_ms=view.now_ms,
                    config=config,
                    fallback=fallback,
                )
                key = common.rank_key(score, job)
                if best is None or key < best[0]:
                    best = key, job_id
            if best is None:
                break
            selected.append(best[1])
        if not _all_fit(view, targets, selected, cap):
            continue
        for job_id in tuple(reversed(selected)):
            reduced = [entry for entry in selected if entry != job_id]
            if _all_fit(view, targets, reduced, cap):
                selected = reduced
        value = sum(
            (
                waiting_value(view, job.tenant, weights[job.tenant], config, fallback)
                for job in targets
            ),
            Decimal(0),
        )
        penalty = sum(
            (
                pause_penalty(jobs[job_id], view, weights[jobs[job_id].tenant], config, fallback)
                for job_id in selected
            ),
            Decimal(0),
        )
        if value > penalty:
            return tuple(selected)
    return ()


def _all_fit(
    view: ClusterView, heads: Sequence[JobView], selection: Sequence[int], cap: int
) -> bool:
    ledger = _Ledger(view, selection, cap)
    return all(ledger.grant(head) for head in heads)


@dataclass(frozen=True, slots=True)
class AdmissionAwareFairDR(FairDR):
    """FairDR whose headroom callback, during a cap with nothing to shed, applies
    ``admission_actions``; notice-time selection, shedding, ledger and charges are FairDR's."""

    def on_headroom(
        self, view: ClusterView, state: FairDRState
    ) -> tuple[list[Action], FairDRState]:
        state = self._observe(view, state)
        weights = self._weights(state)
        actions = common.greedy_headroom_actions(
            view, weights=weights, config=self.config, fallback=state.prediction_fallback
        )
        if all(isinstance(action, Resume) for action in actions):
            aware = admission_actions(
                view,
                [action.job_id for action in actions if isinstance(action, Resume)],
                weights=weights,
                config=self.config,
                fallback=state.prediction_fallback,
            )
            if aware is not None:
                return aware, state
        return actions, state
