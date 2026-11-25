"""A scripted policy whose notice-time pause sets are chosen from outside, by index.

At every notice the policy enumerates the irredundant feasible pause sets with the shared
reserved-power preview (draining included) and pauses the one its state names. Every other
decision is throughput-greedy's: the headroom callback (extra victims during an active cap,
re-pruning during notice, resume order) and the observation window come from a wrapped
``ThroughputGreedy``, whose state is advanced exactly as if it were running. So
throughput-greedy's own run is one of the scripted runs, and an exhaustive search over the
indices can never do worse than throughput-greedy.

By default every set is offered twice: as above (released), and held, which keeps
throughput-greedy's headroom but drops its plan cancellations and resumes until the event
ends, as per-event proportional does. Holding lets a queued job use the power the victims
free, and with one-job supersets it reaches plans that releasing cannot. Per-event
proportional beats the irredundant, released-only space on Toy 1 and on sample instances,
so supersets and holds are the default; ``supersets=False, holds=False`` keeps the
irredundant-only space.

The search chooses a branch by writing ``Sim.policy_state`` of a fresh fork before the
notice is processed (``with_choice``); the state is part of the digest, and the choice is
cleared once used.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.model.records import DirectCharge, JobState
from fairdr.policies.api import Action, ClusterView, Pause
from fairdr.policies.baselines import GreedyState, ThroughputGreedy
from fairdr.policies.common import ReservedProjection

_ALLOCATED = frozenset((JobState.RUNNING, JobState.CHECKPOINTING, JobState.RESTORING))
DEFAULT_MAX_CANDIDATES = 12
"""Candidates per notice the enumeration accepts by default: at most 2**12 previews."""


class InstanceTooLargeError(ValueError):
    """The instance exceeds an explicit limit of the exact search."""


@dataclass(frozen=True, slots=True)
class ScriptState:
    """Throughput-greedy's state, the pending choice and what the last notice offered.

    ``choice`` is the index of the option to take at the notice of ``event_id``; it is
    cleared once used. ``options``, ``chosen`` and ``held`` describe the last notice
    processed; ``holding`` is the event whose victims are held, until it ends.
    """

    base: GreedyState
    event_id: int | None = None
    choice: int | None = None
    options: int = 0
    chosen: tuple[int, ...] = ()
    held: bool = False
    holding: int | None = None


def with_choice(state: ScriptState, event_id: int, choice: int) -> ScriptState:
    """The state that makes the next notice of ``event_id`` take option ``choice``."""
    if type(choice) is not int or choice < 0:
        raise ValueError("The choice must be a nonnegative integer index")
    return replace(state, event_id=event_id, choice=choice)


def pause_options(
    view: ClusterView,
    event: CurtailmentEvent,
    *,
    supersets: bool = False,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> tuple[tuple[int, ...], ...]:
    """Every irredundant pause set that meets the event's target at its start, in order.

    The preview is the shared ``ReservedProjection`` at ``start_ms`` with the event
    announced, so draining and existing plans count exactly as in every greedy policy.
    Feasibility is monotone in the set (more pauses free more and drain no fewer nodes),
    so the irredundant sets are the minimal feasible ones. Candidates are the allocated
    jobs without a plan that free something alone or share a drainable node. When nothing
    is needed, the only option is the empty set; when no set is feasible, the only option
    is every candidate, as a greedy policy would pause them all. ``supersets`` adds each
    minimal set plus one more candidate. Options are ordered by size, then job IDs.
    """
    view = replace(view, active_event=event, announced_target_w=event.target_w)
    projection = ReservedProjection(view, event.start_ms)
    target = event.target_w
    if projection.projected(()) <= target:
        return ((),)
    planned = {plan.job_id for plan in view.pause_plans}
    allocated = sorted(
        job.job_id for job in view.jobs if job.state in _ALLOCATED and job.job_id not in planned
    )
    drainable = {owner for _, owners, _ in projection.drainable for owner in owners}
    reliefs = projection.reliefs(projection.selected(()), allocated)
    candidates = tuple(
        job_id
        for job_id, relief in zip(allocated, reliefs, strict=True)
        if relief > 0 or job_id in drainable
    )
    if len(candidates) > max_candidates:
        raise InstanceTooLargeError(
            f"Event {event.event_id} has {len(candidates)} pause candidates at its notice;"
            f" the limit is {max_candidates}"
        )
    count = len(candidates)
    feasible = [
        projection.projected([candidates[i] for i in range(count) if mask >> i & 1]) <= target
        for mask in range(1 << count)
    ]
    bits = [1 << i for i in range(count)]
    minimal = [
        mask
        for mask in range(1 << count)
        if feasible[mask] and not any(feasible[mask ^ bit] for bit in bits if mask & bit)
    ]
    if not minimal:
        return (candidates,)
    sets = [tuple(candidates[i] for i in range(count) if mask >> i & 1) for mask in minimal]
    if supersets:
        extended = {
            tuple(sorted((*chosen, extra)))
            for chosen in sets
            for extra in candidates
            if extra not in chosen
        }
        sets.extend(extended - set(sets))
    return tuple(sorted(sets, key=lambda chosen: (len(chosen), chosen)))


@dataclass(frozen=True, slots=True)
class ScriptedPolicy:
    """Pause the scripted irredundant set at each notice; act as throughput-greedy otherwise.

    ``base`` supplies the observation window and every headroom decision. The options are
    the sets of ``pause_options`` released, followed, with ``holds``, by the same sets
    held. A notice whose event has no pending choice is an error: the search sets one.
    """

    base: ThroughputGreedy = field(default_factory=lambda: ThroughputGreedy(FairDRConfig()))
    supersets: bool = True
    holds: bool = True
    max_candidates: int = DEFAULT_MAX_CANDIDATES

    @property
    def name(self) -> str:
        return "offline-reference"

    def init_state(self, tenants: Sequence[TenantSpec]) -> ScriptState:
        return ScriptState(self.base.init_state(tenants))

    def on_signal(
        self, view: ClusterView, event: CurtailmentEvent, state: ScriptState
    ) -> tuple[list[Action], ScriptState]:
        _, base = self.base.on_signal(view, event, state.base)
        if state.event_id != event.event_id or state.choice is None:
            raise ValueError(f"No scripted pause set for event {event.event_id}")
        sets = pause_options(
            view, event, supersets=self.supersets, max_candidates=self.max_candidates
        )
        count = len(sets) * (2 if self.holds else 1)
        if state.choice >= count:
            raise ValueError(
                f"Choice {state.choice} is out of range: event {event.event_id} has {count} options"
            )
        chosen = sets[state.choice % len(sets)]
        held = state.choice >= len(sets)
        return [Pause(job_id) for job_id in chosen], ScriptState(
            base, None, None, count, chosen, held, event.event_id if held else None
        )

    def on_headroom(
        self, view: ClusterView, state: ScriptState
    ) -> tuple[list[Action], ScriptState]:
        actions, base = self.base.on_headroom(view, state.base)
        event = view.active_event
        holding = state.holding
        if holding is not None and (
            event is None or event.event_id != holding or view.now_ms >= event.end_ms
        ):
            holding = None
        if holding is not None:
            kept: list[Action] = [action for action in actions if isinstance(action, Pause)]
            actions = kept
        return actions, replace(state, base=base, holding=holding)

    def on_charge(self, charge: DirectCharge, state: ScriptState) -> ScriptState:
        return replace(state, base=self.base.on_charge(charge, state.base))
