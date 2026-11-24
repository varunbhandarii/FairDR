from dataclasses import replace
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.records import PausePlanView
from fairdr.policies import common
from fairdr.policies.api import ClusterView
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.views import ALLOCATED, cluster_views


@given(cluster_views(status="notice"), st.booleans(), st.booleans(), st.booleans())
def test_cached_selection_matches_full_recomputation(
    value: ClusterView,
    drain: bool,
    queue_aware: bool,
    fallback: bool,
) -> None:
    value = replace(value, drain_empty_nodes=drain)
    assert value.active_event is not None
    event = value.active_event
    deadline = event.start_ms
    config = FairDRConfig(queue_aware=queue_aware)
    weights = {tenant.tenant: Decimal(i + 1) for i, tenant in enumerate(value.tenants)}
    candidates = [job for job in value.jobs if job.state in ALLOCATED]
    selected: list[int] = []
    # Deliberately recompute every score after every pick: checks cache invalidation,
    # including global drain thresholds and a changed queue-head penalty.
    while common.projected_reserved_w(value, selected, deadline_ms=deadline) > event.target_w:
        plans = tuple(PausePlanView(i, event.event_id, deadline, None) for i in selected)
        scoring = replace(value, pause_plans=value.pause_plans + plans)
        ranks = []
        for job in candidates:
            if job.job_id in selected:
                continue
            relief = common.marginal_relief_w(value, selected, job.job_id, deadline_ms=deadline)
            if relief <= 0:
                continue
            score = common.greedy_score(
                job,
                scoring,
                relief,
                weight=weights[job.tenant],
                deadline_ms=deadline,
                config=config,
                fallback=fallback,
            )
            rank, tenant, identifier = common.rank_key(score, job)
            ranks.append((rank, -relief if score.is_infinite() else 0, tenant, identifier))
        if not ranks:
            break
        selected.append(min(ranks)[-1])
    assert common.select_greedy(
        value,
        target_w=event.target_w,
        deadline_ms=deadline,
        weights=weights,
        candidates=[job.job_id for job in candidates],
        config=config,
        fallback=fallback,
    ) == tuple(selected)


@given(cluster_views(status="notice"), cluster_views(status="active"), st.booleans())
def test_eta_zero_matches_real_greedy_with_draining(
    notice: ClusterView,
    active: ClusterView,
    queue_aware: bool,
) -> None:
    config = FairDRConfig(eta=Decimal(0), queue_aware=queue_aware)
    fairdr, greedy = FairDR(config), ThroughputGreedy(config)
    for value in (notice, active):
        value = replace(value, drain_empty_nodes=True)
        assert value.active_event is not None
        fs, gs = fairdr.init_state(value.tenants), greedy.init_state(value.tenants)
        if value.now_ms <= value.active_event.start_ms:
            assert (
                fairdr.on_signal(value, value.active_event, fs)[0]
                == greedy.on_signal(value, value.active_event, gs)[0]
            )
        assert fairdr.on_headroom(value, fs)[0] == greedy.on_headroom(value, gs)[0]
