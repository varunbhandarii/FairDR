"""Admission-aware Reprieve on hand-derived toys, and its flag-off identity.

Toys: host 0 W, 30 W bare and allocated idle, 240 W active per GPU, so an 8-GPU running
job adds 8 * 210 = 1,680 W to an empty node's 240 W. One node per tenant. The cap is
active, with one hour left (end - now = 3.6e6 ms); debts are zero, so every weight is 1.
"""

from dataclasses import replace
from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.model.records import JobState
from fairdr.policies.admission import AdmissionAwareFairDR, pause_penalty, waiting_value
from fairdr.policies.api import ClusterView, Pause, Resume
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.views import POWER, JobDraft, cluster_view, cluster_views, tenants

HOUR = 3_600_000
START = 1_000
NOW = START + HOUR
FLAT = replace(POWER, host_w=0, bare_idle_w=30, allocated_idle_w=30)
TWO = tenants(("A", 1), ("B", 1))
CONFIG = FairDRConfig()


def active(drafts: tuple[JobDraft, ...], target_w: int) -> ClusterView:
    event = CurtailmentEvent(1, 0, START, START + 2 * HOUR, target_w)
    return cluster_view(TWO, drafts, now_ms=NOW, event=event, power=FLAT)


def headroom(aware: bool, view: ClusterView):
    policy = AdmissionAwareFairDR(CONFIG) if aware else FairDR(CONFIG)
    return policy.on_headroom(view, policy.init_state(view.tenants))[0]


def short(job_id: int, state: JobState = JobState.QUEUED) -> JobDraft:
    """B's 8-GPU job predicted at the 10 s floor: waiting out the hour is worth 360."""
    return JobDraft(
        job_id,
        "B",
        gpus=8,
        state=state,
        submit_ms=job_id,
        state_enter_ms=job_id,
        predicted_service_ms=10_000,
    )


RUNNING_A = JobDraft(
    1, "A", gpus=8, predicted_service_ms=10**9, progress_ms=1_800_000, restore_ms=40_000
)


def test_power_goes_to_the_deferred_head_before_a_resume() -> None:
    # A's 8-GPU job p is paused; B's 8-GPU head h is cap-deferred. Reserved 240 + 240 W,
    # cap 2,160 W: one 8-GPU admission fits. Reprieve requests p's resume, which the
    # dispatcher would serve before h. With the flag on the power is kept for h, and p's
    # resume (which would not fit after h) is not requested.
    drafts = (
        JobDraft(1, "A", gpus=8, state=JobState.PAUSED, state_enter_ms=START),
        short(2, JobState.DEFERRED),
    )
    view = active(drafts, 2_160)
    assert view.reserved_power_w == 480
    assert headroom(False, view) == [Resume(1)]
    assert headroom(True, view) == []


def test_a_cheap_victim_is_paused_to_admit_a_valuable_head() -> None:
    # A's running job a (8 GPUs, 30 min since its last checkpoint, 40 s restore, 1e9 ms
    # predicted) fills A's node: 1,920 + 240 = 2,160 W, the cap. B's head h and the job
    # behind it are predicted at the floor: value 360 + 360 = 720. Pausing a now rolls back
    # 30 min: Delta = (3.6e6 + 1.8e6 + 4e4) / 1e9 = 0.00544 and lambda * c = 1e-6 * 8 *
    # 1.84e6 = 14.72, a penalty of 14.72544 < 720. Without a, h's admission is
    # 2,160 - 1,680 + 1,680 = 2,160 W, which fits.
    view = active((RUNNING_A, short(2, JobState.DEFERRED), short(3)), 2_160)
    jobs = {job.job_id: job for job in view.jobs}
    assert waiting_value(view, "B", Decimal(1), CONFIG, False) == 720
    assert pause_penalty(jobs[1], view, Decimal(1), CONFIG, False) == Decimal("14.72544")
    assert headroom(False, view) == []
    assert headroom(True, view) == [Pause(1)]


def test_no_victim_when_the_head_is_worth_less_than_the_pause() -> None:
    # The same, but h is predicted at 1e9 ms and nothing waits behind it: its value is
    # 3.6e6 / 1e9 = 0.0036 < 14.72544, so nothing is paused.
    head = replace(short(2, JobState.DEFERRED), predicted_service_ms=10**9)
    view = active((RUNNING_A, head), 2_160)
    assert headroom(True, view) == []


def test_a_tenant_with_its_own_queue_supplies_no_victim() -> None:
    # A also has a queued job: pausing a would hand A's node to A's own queue, not to h.
    queued_a = JobDraft(4, "A", gpus=8, state=JobState.QUEUED, submit_ms=4, state_enter_ms=4)
    view = active((RUNNING_A, short(2, JobState.DEFERRED), short(3), queued_a), 2_160)
    assert headroom(True, view) == []


def test_the_head_tenant_may_give_up_its_own_job() -> None:
    # B's own running job b (2 GPUs on B's node) is the only victim: pausing it frees 420 W
    # and 2 slots. B's 6-GPU head needs 6 * 210 = 1,260 W; reserved is 1,920 (A full, A has
    # a queue so it is ineligible) + 240 + 420 = 2,580 W, cap 2,580 + 840 = 3,420 W short
    # of 1,260 by 420 W until b is paused.
    queued_a = JobDraft(4, "A", gpus=8, state=JobState.QUEUED, submit_ms=4, state_enter_ms=4)
    own = JobDraft(5, "B", gpus=2, predicted_service_ms=10**9, progress_ms=60_000)
    head = replace(short(2, JobState.DEFERRED), gpus=6)
    view = active((RUNNING_A, queued_a, own, head, short(3)), 3_420)
    assert view.reserved_power_w == 2_580
    assert headroom(True, view) == [Pause(5)]


@given(cluster_views(), st.booleans())
def test_eta_zero_with_the_flag_off_is_throughput_greedy(value: ClusterView, drain: bool) -> None:
    # With the flag off the runner builds plain FairDR, which at eta = 0 is throughput-greedy.
    view = replace(value, drain_empty_nodes=drain)
    config = FairDRConfig(eta=Decimal(0))
    reprieve, greedy = FairDR(config), ThroughputGreedy(config)
    event = view.active_event
    first, second = reprieve.init_state(view.tenants), greedy.init_state(view.tenants)
    if event is not None and view.now_ms < event.start_ms:
        assert reprieve.on_signal(view, event, first)[0] == greedy.on_signal(view, event, second)[0]
    assert reprieve.on_headroom(view, first)[0] == greedy.on_headroom(view, second)[0]


def test_the_runner_builds_the_variant_only_when_the_flag_is_on() -> None:
    from pathlib import Path

    from fairdr.config import load_config
    from fairdr.experiments.inputs import build_policy

    base = load_config(Path("configs/scenarios/venus_top5_2day.yaml"))
    raw = base.model_dump()
    raw["policy"]["name"] = "fairdr"
    off = type(base).model_validate(raw)
    assert type(build_policy(off, (), 0, ())) is FairDR
    raw["policy"]["admission_aware"] = True
    on = type(base).model_validate(raw)
    assert type(build_policy(on, (), 0, ())) is AdmissionAwareFairDR


def test_the_flag_enters_the_run_identity_only_when_on() -> None:
    from pathlib import Path

    from fairdr.config import load_config
    from fairdr.experiments.identity import canonical_config

    base = load_config(Path("configs/scenarios/venus_top5_2day.yaml"))
    raw = base.model_dump()
    assert b"admission_aware" not in canonical_config(base)
    raw["policy"]["admission_aware"] = False
    assert canonical_config(type(base).model_validate(raw)) == canonical_config(base)
    raw["policy"]["admission_aware"] = True
    assert b'"admission_aware":true' in canonical_config(type(base).model_validate(raw))
