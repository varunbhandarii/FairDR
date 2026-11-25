"""The prediction-free fallback switches exactly at its residual threshold, through the
policy callbacks: the strict threshold, the minimum sample count, the slowdown floor in
the denominator, exact decimal thresholds and recovery as the window turns over."""

from decimal import Decimal

from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import FairDRConfig
from fairdr.model.inputs import CurtailmentEvent
from fairdr.policies.api import ClusterView, CompletionObservation
from fairdr.policies.fairdr import FairDR, FairDRState
from tests.fixtures.views import cluster_view, tenants

SPECS = tenants(("A", 1))


def view(completions: list[CompletionObservation], now_ms: int = 10**9) -> ClusterView:
    return cluster_view(SPECS, (), now_ms=now_ms, new_completions=completions)


def done(job_id: int, predicted_ms: int, observed_ms: int) -> CompletionObservation:
    return CompletionObservation(job_id, "A", job_id, predicted_ms, observed_ms)


def mode(completions: list[CompletionObservation], config: FairDRConfig | None = None) -> bool:
    policy = FairDR(config or FairDRConfig())
    return policy.on_headroom(view(completions), policy.init_state(SPECS))[1].prediction_fallback


def test_the_threshold_is_strict() -> None:
    # Eight residuals of 25,000 / 100,000 = 0.25 each: the mean equals the threshold.
    exact = [done(i, 125_000, 100_000) for i in range(8)]
    assert not mode(exact)
    assert mode([*exact[:-1], done(7, 125_001, 100_000)])
    assert mode([*exact[:-1], done(7, 74_999, 100_000)])


def test_fewer_than_the_minimum_samples_never_trigger() -> None:
    wild = [done(i, 10**8, 100_000) for i in range(8)]
    assert not mode(wild[:7])
    assert mode(wild)
    assert mode(wild[:1], FairDRConfig(residual_min_samples=1))


def test_the_denominator_is_at_least_the_slowdown_floor() -> None:
    # Observed 1,000 ms is below the 10 s floor: |3,500 - 1,000| / 10,000 = 0.25 exactly,
    # where dividing by the observed service would give 2.5.
    at_floor = [done(i, 3_500, 1_000) for i in range(8)]
    assert not mode(at_floor)
    assert mode([*at_floor[:-1], done(7, 3_501, 1_000)])
    assert mode(at_floor, FairDRConfig(slowdown_floor_ms=9_999))


def test_a_decimal_threshold_is_exact() -> None:
    tenth = [done(i, 110_000, 100_000) for i in range(8)]
    assert not mode(tenth, FairDRConfig(residual_threshold=Decimal("0.1")))
    assert mode(tenth, FairDRConfig(residual_threshold=Decimal("0.09999999999999999")))


def test_the_mode_follows_the_window_in_every_callback() -> None:
    policy = FairDR(FairDRConfig())
    state: FairDRState = policy.init_state(SPECS)
    state = policy.on_headroom(view([done(i, 10**8, 100_000) for i in range(8)]), state)[1]
    assert state.prediction_fallback
    # 31 exact completions leave one bad observation in the 32-wide window: 1/32 of a
    # residual of 999 is above 0.25, so the mode stays on.
    exact = [CompletionObservation(100 + i, "A", 100 + i, 50_000, 50_000) for i in range(31)]
    state = policy.on_headroom(view(exact), state)[1]
    assert state.prediction_fallback and len(state.completions) == 32
    # One more exact completion evicts the last bad one and the mode recovers.
    last = [CompletionObservation(200, "A", 200, 50_000, 50_000)]
    event = CurtailmentEvent(1, 10**9, 10**9 + 1, 10**9 + 2, 0)
    announced = cluster_view(SPECS, (), now_ms=10**9, event=event, new_completions=last)
    state = policy.on_signal(announced, event, state)[1]
    assert not state.prediction_fallback


@given(
    st.lists(
        st.tuples(st.integers(1, 10**8), st.integers(0, 10**6)),
        min_size=0,
        max_size=64,
        unique_by=lambda entry: entry[1],
    )
)
def test_exact_predictions_never_trigger(entries: list[tuple[int, int]]) -> None:
    completions = sorted(
        (
            CompletionObservation(job_id, "A", job_id, service, service)
            for service, job_id in entries
        ),
        key=lambda entry: (entry.completed_ms, entry.job_id),
    )
    assert not mode(completions, FairDRConfig(residual_min_samples=1))
