"""Reprieve's large-eta limit on hand-derived toys, against the explicit least-debt-first
(LEX) and water-filling selectors of ``fairdr.policies.limits``.

Unless a toy says otherwise: host 0 W, 30 W bare and allocated idle and 240 W active per
GPU, so a paused running GPU frees 210 W; checkpoint stall 0, so a running job's expected
extra delay is ``T = H + restore`` with ``H`` = 30 min; lambda = 1e-6 per GPU-ms and a
10 s floor. Debts are in ms per quota GPU.
"""

from dataclasses import replace
from decimal import Decimal, localcontext
from fractions import Fraction

from hypothesis import assume, given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent, TenantSpec
from fairdr.policies import common
from fairdr.policies.api import Action, ClusterView, CurtailmentPolicy, Pause
from fairdr.policies.fairdr import FairDR, FairDRState
from fairdr.policies.limits import (
    LeastDebtFirst,
    WaterFilling,
    limit_rank,
    predicted_charge_gpu_ms,
    score_terms,
    tenant_debts,
)
from tests.fixtures.views import ALLOCATED, POWER, JobDraft, cluster_view, cluster_views, tenants

MINUTE = 60_000
H = 30 * MINUTE
EVENT = CurtailmentEvent(1, 0, MINUTE, MINUTE + H, 0)
FLAT = replace(POWER, host_w=0, bare_idle_w=30, allocated_idle_w=30)
TWO = tenants(("A", 1), ("B", 1))


def ledger(specs: tuple[TenantSpec, ...], debts_ms: dict[str, int]) -> FairDRState:
    """FairDR's state with the given debts (C_i = debt * quota)."""
    state = FairDR(FairDRConfig()).init_state(specs)
    return replace(
        state,
        debts=tuple(
            replace(row, charged_gpu_ms=debts_ms.get(row.tenant, 0) * row.quota_gpus)
            for row in state.debts
        ),
    )


def notice(
    specs: tuple[TenantSpec, ...], drafts: tuple[JobDraft, ...], need_w: int, **power: int
) -> tuple[ClusterView, CurtailmentEvent]:
    model = replace(FLAT, **power) if power else FLAT
    probe = cluster_view(specs, drafts, event=EVENT, power=model)
    event = replace(EVENT, target_w=probe.reserved_power_w - need_w)
    view = cluster_view(specs, drafts, event=event, power=model)
    return replace(view, drain_empty_nodes=model.drain_empty_nodes), event


def signal(
    policy: CurtailmentPolicy[FairDRState],
    view: ClusterView,
    event: CurtailmentEvent,
    state: FairDRState,
) -> list[Action]:
    return policy.on_signal(view, event, state)[0]


def fairdr(eta: int) -> FairDR:
    return FairDR(FairDRConfig(eta=Decimal(eta)))


def test_counterexample_least_debt_first_is_not_min_max() -> None:
    # A (debt 0) runs a: 8 GPUs, restore 30 min, so T = 60 min and pausing it adds
    # 8 * 60 / 8 = 60 min to A. B (debt 10 min) runs b: 1 GPU, restore 10 min, T = 40 min,
    # adding 1 * 40 / 8 = 5 min to B. Either job covers the 210 W need.
    drafts = (
        JobDraft(1, "A", gpus=8, ckpt_stall_ms=0, restore_ms=H),
        JobDraft(2, "B", gpus=1, ckpt_stall_ms=0, restore_ms=10 * MINUTE),
    )
    view, event = notice(TWO, drafts, 210)
    state = ledger(TWO, {"B": 10 * MINUTE})
    # LEX: A is the least-indebted tenant -> a; debts after: A 60, B 10 (max 60 min).
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(1)]
    # Water-filling: A after a would be 60 min, B after b 15 min -> b (max 15 min).
    assert signal(WaterFilling(FairDRConfig()), view, event, state) == [Pause(2)]
    jobs = {job.job_id: job for job in view.jobs}
    assert predicted_charge_gpu_ms(jobs[1], view, deadline_ms=MINUTE, fallback=False) == (
        8 * 60 * MINUTE
    )
    assert predicted_charge_gpu_ms(jobs[2], view, deadline_ms=MINUTE, fallback=False) == (
        40 * MINUTE
    )
    # Reprieve. Unweighted scores: a 1680 / (1 + 14.4) = 109.09; b 210 / (2/3 + 0.6) =
    # 165.79. Mean debt 5 min, so w_A = 1 and w_B = 3^eta: at eta = 1 b drops to
    # 210 / (2 + 0.6) = 80.77 and every eta >= 1 takes LEX's a.
    assert signal(fairdr(0), view, event, state) == [Pause(2)]
    for eta in (1, 4, 1024):
        assert signal(fairdr(eta), view, event, state) == [Pause(1)]


def test_vanishing_checkpoint_term_switches_the_victim_above_eta_5_27() -> None:
    # One tenant with positive debt, so w = 2^eta. x: restore 10 min and a 10^9 ms
    # prediction: Delta = 2.4e6 / 1e9 = 0.0024 and lambda * c = 0.6. y: no restore and a
    # 10^8 ms prediction: Delta = 1.8e6 / 1e8 = 0.018 and lambda * c = 0. Scores
    # 210 / (0.0024 w + 0.6) and 210 / (0.018 w): x wins once 0.0156 w > 0.6, w > 38.46,
    # eta > log2(38.46) = 5.27. LEX ranks positive debt by p / Delta: x 87,500 > y 11,667.
    specs = tenants(("A", 1))
    drafts = (
        JobDraft(1, "A", ckpt_stall_ms=0, restore_ms=10 * MINUTE, predicted_service_ms=10**9),
        JobDraft(2, "A", ckpt_stall_ms=0, restore_ms=0, predicted_service_ms=10**8),
    )
    view, event = notice(specs, drafts, 210)
    state = ledger(specs, {"A": 10 * MINUTE})
    for eta in (0, 1, 5):
        assert signal(fairdr(eta), view, event, state) == [Pause(2)]
    for eta in (6, 64, 1024):
        assert signal(fairdr(eta), view, event, state) == [Pause(1)]
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(1)]


def test_equal_positive_debts_rank_jointly_by_relief_per_slowdown() -> None:
    # The same two jobs as the vanishing-term toy, in two tenants with equal debt: both
    # weights are 2^eta, so the tenants compete as one and the switch is the same.
    drafts = (
        JobDraft(1, "A", ckpt_stall_ms=0, restore_ms=10 * MINUTE, predicted_service_ms=10**9),
        JobDraft(2, "B", ckpt_stall_ms=0, restore_ms=0, predicted_service_ms=10**8),
    )
    view, event = notice(TWO, drafts, 210)
    state = ledger(TWO, {"A": 10 * MINUTE, "B": 10 * MINUTE})
    assert signal(fairdr(5), view, event, state) == [Pause(2)]
    assert signal(fairdr(6), view, event, state) == [Pause(1)]
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(1)]


def test_zero_debts_keep_every_weight_at_one_and_lex_is_throughput_greedy() -> None:
    # The counterexample's jobs with no debt anywhere: the mean debt is zero, every weight
    # is 1 at every eta, and LEX's single zero level ranks by p / (Delta + lambda c).
    drafts = (
        JobDraft(1, "A", gpus=8, ckpt_stall_ms=0, restore_ms=H),
        JobDraft(2, "B", gpus=1, ckpt_stall_ms=0, restore_ms=10 * MINUTE),
    )
    view, event = notice(TWO, drafts, 210)
    state = ledger(TWO, {})
    for eta in (0, 1, 1024):
        assert signal(fairdr(eta), view, event, state) == [Pause(2)]
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(2)]
    # A zero-debt tenant keeps weight 1 even when another tenant has debt: it is ranked
    # by the unweighted score inside LEX's lowest level (a: 109.09 against the zero-debt
    # tenant's own alternatives only).
    state = ledger(tenants(("A", 1), ("B", 1), ("C", 1)), {"C": 10 * MINUTE})
    three = tenants(("A", 1), ("B", 1), ("C", 1))
    view, event = notice(three, drafts, 210)
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(2)]
    assert signal(fairdr(1024), view, event, state) == [Pause(2)]


def test_overshoot_is_the_whole_gang() -> None:
    # A (debt 0) has one 8-GPU job; B (debt 10 min) one 8-GPU job. The need is 1 W: LEX
    # pauses A's whole gang, freeing 1,680 W, an overshoot of 1,679 W. There is no
    # fractional pause, so the debt it adds (8 * 30 min / 8 = 30 min) is the gang's.
    drafts = (
        JobDraft(1, "A", gpus=8, ckpt_stall_ms=0, restore_ms=0),
        JobDraft(2, "B", gpus=8, ckpt_stall_ms=0, restore_ms=0),
    )
    view, event = notice(TWO, drafts, 1)
    state = ledger(TWO, {"B": 10 * MINUTE})
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(1)]
    assert (
        view.reserved_power_w
        - common.projected_reserved_w(view, (1,), deadline_ms=MINUTE)
        - (view.reserved_power_w - event.target_w)
        == 1_679
    )
    # Water-filling compares A at 30 min with B at 40 min and also pauses A.
    assert signal(WaterFilling(FairDRConfig()), view, event, state) == [Pause(1)]
    assert signal(fairdr(1024), view, event, state) == [Pause(1)]


def test_stale_debt_keeps_lex_in_one_tenant_and_the_prune_drops_the_first_pick() -> None:
    # A (debt 0): a1 1 GPU with a 7.2e6 ms prediction (Delta 0.25, score 840) and a2
    # 2 GPUs with 1.8e6 ms (Delta 1, score 420). B (debt 10 min): b 2 GPUs. Need 300 W.
    # LEX takes a1 (210 W, short) and, debt not being updated, a2 (420 W) from A again;
    # the prune then drops a1 because a2 alone covers 300 W.
    drafts = (
        JobDraft(1, "A", ckpt_stall_ms=0, restore_ms=0, predicted_service_ms=4 * H),
        JobDraft(2, "A", gpus=2, ckpt_stall_ms=0, restore_ms=0, predicted_service_ms=H),
        JobDraft(3, "B", gpus=2, ckpt_stall_ms=0, restore_ms=0, predicted_service_ms=H),
    )
    view, event = notice(TWO, drafts, 300)
    state = ledger(TWO, {"B": 10 * MINUTE})
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(2)]
    assert signal(fairdr(1024), view, event, state) == [Pause(2)]


def test_draining_makes_the_second_pick_from_a_tenant_free_its_node() -> None:
    # Host 560 W, 30 W bare idle, draining on. A (debt 0): a1 and a2, 4 GPUs each, sharing
    # node 0. B (debt 10 min): b, 8 GPUs on node 1. Each node reserves 560 + 8 * 240 =
    # 2,480 W; target 2,480 W, a need of 2,480 W. LEX takes a1 (840 W) and then a2, whose
    # marginal relief is 840 + 800 = 1,640 W because node 0 drains once both are paused.
    # Unweighted, b (2,480 W with its node's drain) outranks a1 and covers the need alone.
    drafts = (
        JobDraft(1, "A", gpus=4, ckpt_stall_ms=0, restore_ms=0),
        JobDraft(2, "A", gpus=4, ckpt_stall_ms=0, restore_ms=0),
        JobDraft(3, "B", gpus=8, ckpt_stall_ms=0, restore_ms=0),
    )
    view, event = notice(TWO, drafts, 2_480, host_w=560, drain_empty_nodes=True)
    assert view.reserved_power_w == 4_960
    assert common.marginal_relief_w(view, (), 1, deadline_ms=MINUTE) == 840
    assert common.marginal_relief_w(view, (1,), 2, deadline_ms=MINUTE) == 1_640
    assert common.marginal_relief_w(view, (), 3, deadline_ms=MINUTE) == 2_480
    state = ledger(TWO, {"B": 10 * MINUTE})
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(1), Pause(2)]
    assert signal(WaterFilling(FairDRConfig()), view, event, state) == [Pause(1), Pause(2)]
    assert signal(fairdr(0), view, event, state) == [Pause(3)]
    assert signal(fairdr(1024), view, event, state) == [Pause(1), Pause(2)]


@given(cluster_views(status="notice"), st.booleans(), st.booleans(), st.data())
def test_score_terms_reproduce_greedy_score(
    value: ClusterView, queue_aware: bool, fallback: bool, data: st.DataObject
) -> None:
    assert value.active_event is not None
    config = FairDRConfig(queue_aware=queue_aware)
    deadline = value.active_event.start_ms
    weight = Decimal(data.draw(st.integers(1, 10**6))) / Decimal(data.draw(st.integers(1, 7)))
    weight = max(weight, Decimal(1))
    for job in value.jobs:
        if job.state not in ALLOCATED:
            continue
        slowdown, overhead = score_terms(
            job, value, deadline_ms=deadline, config=config, fallback=fallback
        )
        expected = common.greedy_score(
            job, value, 210, weight=weight, deadline_ms=deadline, config=config, fallback=fallback
        )
        with localcontext(common._CONTEXT):
            denominator = weight * slowdown + overhead
            got = Decimal("Infinity") if denominator == 0 else Decimal(210) / denominator
        assert got == expected


DEBT_LEVELS = (0, MINUTE, 2 * MINUTE, 4 * MINUTE, 8 * MINUTE)


@given(
    cluster_views(),
    st.booleans(),
    st.booleans(),
    st.lists(st.sampled_from(DEBT_LEVELS), min_size=3, max_size=3),
)
def test_reprieve_at_huge_eta_takes_lex_decisions_when_debts_are_separated(
    value: ClusterView, drain: bool, queue_aware: bool, levels: list[int]
) -> None:
    # Debt ratios of at least (Dbar + 2m) / (Dbar + m) >= 1.1 and eta = 65,536 put every
    # weight ratio far beyond any score ratio these views produce, so the ranking is LEX's.
    # At such weights B / (w A) is below Reprieve's 24-digit ranking, so candidates of one
    # positive debt level with equal p / A tie on job_id there and on B / A in LEX; views
    # with such a tie are left out.
    view = replace(value, drain_empty_nodes=drain)
    config = FairDRConfig(eta=Decimal(65_536), queue_aware=queue_aware)
    debts = {spec.tenant: levels[index] for index, spec in enumerate(view.tenants)}
    assume(not _equal_positive_level_ranks(view, debts, config))
    state = ledger(view.tenants, debts)
    reprieve, lex = FairDR(config), LeastDebtFirst(config)
    event = view.active_event
    if event is not None and view.now_ms < event.start_ms:
        assert reprieve.on_signal(view, event, state)[0] == lex.on_signal(view, event, state)[0]
    assert reprieve.on_headroom(view, state)[0] == lex.on_headroom(view, state)[0]


def _equal_positive_level_ranks(
    view: ClusterView, debts: dict[str, int], config: FairDRConfig
) -> bool:
    """Whether LEX's greedy loop meets two best candidates at one positive debt level with
    the same rounded p / A, at notice or in headroom (where the two rules may differ)."""
    event = view.active_event
    if event is None:
        return False
    window = common.update_observations((), view.new_completions, size=config.residual_window)
    fallback = common.prediction_fallback(window, config)
    deadline = max(view.now_ms, event.start_ms)
    if view.now_ms < event.start_ms:
        view = replace(view, announced_target_w=event.target_w)
    projection = common.ReservedProjection(view, deadline)
    planned = {plan.job_id for plan in view.pause_plans}
    jobs = {job.job_id: job for job in view.jobs}
    pool = sorted(j.job_id for j in view.jobs if j.state in ALLOCATED and j.job_id not in planned)
    expanded = projection.selected(())
    while projection.evaluate(expanded)[0] > event.target_w:
        order = [job_id for job_id in pool if job_id not in expanded]
        keys = sorted(
            limit_rank(
                jobs[job_id],
                view,
                relief,
                Fraction(debts[jobs[job_id].tenant]),
                deadline_ms=deadline,
                config=config,
                fallback=fallback,
            )
            + (job_id,)
            for job_id, relief in zip(order, projection.reliefs(expanded, order), strict=True)
            if relief > 0
        )
        if not keys:
            return False
        if len(keys) > 1 and keys[0][0] > 0 and keys[0][:2] == keys[1][:2]:
            return True
        expanded.add(keys[0][-1])
    return False


def test_tenant_debts_are_exact_fractions() -> None:
    state = ledger(TWO, {"A": 7})
    assert tenant_debts(state) == {"A": Fraction(7), "B": Fraction(0)}


def test_equal_relief_per_slowdown_goes_to_the_smaller_overhead_ratio() -> None:
    # One tenant with positive debt. x (job 2): 1 GPU at 240 W; y (job 1): 2 GPUs at 135 W.
    # Both free 210 W, both have T = 30 + 10 min and the same prediction, so p / A is equal;
    # y's checkpoint term is twice x's (B = lambda * gpus * restore), so B / A is smaller for
    # x and p / (w A + B) is larger for x at every finite weight. LEX takes x where the
    # identifier tie would take y. Reprieve agrees at eta = 32; at eta = 1024 the weight
    # 2^1024 pushes B / (w A) below the 24-digit ranking and its tie falls back to job_id.
    specs = tenants(("A", 1))
    drafts = (
        JobDraft(1, "A", gpus=2, active_gpu_w=135, ckpt_stall_ms=0, restore_ms=10 * MINUTE),
        JobDraft(2, "A", gpus=1, ckpt_stall_ms=0, restore_ms=10 * MINUTE),
    )
    view, event = notice(specs, drafts, 210)
    state = ledger(specs, {"A": 10 * MINUTE})
    assert signal(LeastDebtFirst(FairDRConfig()), view, event, state) == [Pause(2)]
    assert signal(fairdr(32), view, event, state) == [Pause(2)]
    assert signal(fairdr(1024), view, event, state) == [Pause(1)]
