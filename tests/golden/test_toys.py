"""Toy oracles: the engine and policies must reproduce the hand-written golden files exactly.

The CSV files beside this module are transcribed by hand from the toy instances and are
never written by code; there is no regeneration path. Comparisons are exact.
"""

import csv
import difflib
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from fairdr.core.engine import EngineInputs, create_sim, observe_jobs, records, run_until
from fairdr.experiments.attribution import AttributionResult, run_attribution
from fairdr.metrics.core import (
    RunMetrics,
    all_charges,
    charge_audit,
    observation_audit,
    power_changes,
    run_metrics,
)
from fairdr.metrics.placebo import shaken_tests, tenant_tests
from fairdr.model.records import DirectCharge, JobObservation, SimRecords, TransitionKind
from fairdr.policies.api import CurtailmentPolicy
from fairdr.policies.baselines import ThroughputGreedy
from fairdr.policies.fairdr import FairDR
from tests.fixtures.toys import MINUTE_MS, TOYS, ToyPolicy

GOLDEN = Path(__file__).parent
TOY_WINDOW_MS = 720 * MINUTE_MS
"""The toys' attribution window ``W`` (the 12-hour sensitivity window the oracle was written
for); placebo picks use root seed 0."""
CASES = [
    pytest.param(toy, policy, id=f"{toy}/{policy.label}")
    for toy, (_, policies) in TOYS.items()
    for policy in policies
]

type Row = tuple[str, ...]


def _policy(policy: ToyPolicy) -> CurtailmentPolicy[Any]:
    classes: dict[str, Callable[..., CurtailmentPolicy[Any]]] = {
        "fairdr": FairDR,
        "throughput-greedy": ThroughputGreedy,
    }
    return classes[policy.name](policy.config)


def _run(
    inputs: EngineInputs, policy: CurtailmentPolicy[Any]
) -> tuple[SimRecords, tuple[JobObservation, ...]]:
    try:
        sim = run_until(create_sim(inputs, policy), inputs.horizon_ms)
    except NotImplementedError as error:
        pytest.skip(f"Needs the engine and the policy implementation: {error}")
    return records(sim), observe_jobs(sim)


def _read(path: Path) -> tuple[Row, list[Row]]:
    with path.open(encoding="utf-8", newline="") as stream:
        header, *rows = csv.reader(stream)
    return tuple(header), [tuple(row) for row in rows]


def _assert_rows(path: Path, header: Row, actual: list[Row]) -> None:
    expected_header, expected = _read(path)
    assert expected_header == header, f"{path.name}: unexpected columns"
    if actual != expected:
        diff = difflib.unified_diff(
            [",".join(row) for row in expected],
            [",".join(row) for row in actual],
            "golden",
            "actual",
            lineterm="",
        )
        pytest.fail(f"{path.parent.name}/{path.name} differs:\n" + "\n".join(diff))


def _episodes(charges: tuple[DirectCharge, ...]) -> list[Row]:
    """Merge contiguous slices per (job, cause, kind); drop zero-length interval rows."""
    merged: list[list[Any]] = []
    for charge in sorted(
        charges,
        key=lambda c: (c.job_id, c.cause_event_id, c.kind, c.interval_start_ms, c.record_id),
    ):
        if charge.kind != "rollback" and charge.duration_ms == 0:
            continue
        key = [charge.job_id, charge.cause_event_id, charge.kind]
        last = merged[-1] if merged else None
        if (
            last is not None
            and charge.kind != "rollback"
            and last[:3] == key
            and last[4] == charge.interval_start_ms
        ):
            last[4] = charge.interval_end_ms
            last[5] += charge.duration_ms
            last[6] += charge.gpu_ms
        else:
            merged.append(
                [
                    *key,
                    charge.interval_start_ms,
                    charge.interval_end_ms,
                    charge.duration_ms,
                    charge.gpu_ms,
                ]
            )
    merged.sort(key=lambda row: (row[0], row[3], row[4], row[2]))
    return [tuple(str(value) for value in row) for row in merged]


def _metric_values(metrics: RunMetrics) -> dict[tuple[str, str], Fraction]:
    values: dict[tuple[str, str], Fraction | int | None] = {
        ("exposure", ""): len(metrics.exposure),
        ("censored", ""): len(metrics.censored),
        ("M1", metrics.worst_tenant): metrics.worst_slowdown,
        ("M2", ""): metrics.mean_slowdown,
        ("M3_gini", ""): metrics.gini,
        ("M3_clipped", ""): metrics.clipped_tenants,
        ("M4_p95", ""): metrics.p95_slowdown,
        ("M4_affected_share", ""): metrics.affected_share,
        ("M4_p95_affected", ""): metrics.p95_affected_slowdown,
        ("M5_useful_gpu_h", ""): Fraction(metrics.useful_gpu_ms, 3_600_000),
        ("M5_ratio", ""): metrics.useful_ratio,
        ("M6_wasted_gpu_h", ""): metrics.wasted_gpu_hours,
        ("jain", ""): metrics.jain,
        ("jain_total", ""): metrics.jain_total,
        ("energy_mj", ""): metrics.energy_mj,
        ("rho_max", ""): metrics.worst_fair_share_slowdown,
    }
    for name, table in (
        ("AS", metrics.attributed_slowdown),
        ("BSD", metrics.bounded_slowdown),
        ("x", metrics.tenant_slowdown),
        ("Gq", metrics.attributed_gpu_per_quota_ms),
        ("direct_share", metrics.direct_share),
        ("ideal", metrics.fair_share_ideal_ms),
        ("rho", metrics.fair_share_slowdown),
        ("rho_tenant", metrics.tenant_fair_share_slowdown),
    ):
        for key, value in table.items():
            values[(name, str(key))] = value
    return {key: Fraction(value) for key, value in values.items() if value is not None}


@pytest.mark.parametrize(("toy", "policy"), CASES)
def test_toy_reproduces_the_golden_files(toy: str, policy: ToyPolicy) -> None:
    folder = GOLDEN / toy / policy.label
    build = TOYS[toy][0]
    inputs = build()
    log, observations = _run(inputs, _policy(policy))
    reference_inputs = build(events=False)
    _, reference = _run(reference_inputs, _policy(policy))

    assert charge_audit(log) == ()
    assert observation_audit(inputs.jobs, observations, inputs.horizon_ms) == ()
    assert log.violations == ()
    assert all(not observation.pending_charges for observation in observations)

    _assert_rows(
        folder / "transitions.csv",
        ("time_ms", "job_id", "state_before", "state_after", "reason"),
        [
            (
                str(record.time_ms),
                str(record.job_id),
                record.state_before.value,
                record.state_after.value,
                record.reason.value,
            )
            for record in log.transitions
            if record.kind is TransitionKind.JOB_STATE
            and record.state_before is not None
            and record.state_after is not None
        ],
    )
    charges = all_charges(log, observations)
    _assert_rows(
        folder / "charges.csv",
        (
            "job_id",
            "cause_event_id",
            "kind",
            "interval_start_ms",
            "interval_end_ms",
            "duration_ms",
            "gpu_ms",
        ),
        _episodes(charges),
    )
    _assert_rows(
        folder / "power.csv",
        ("time_ms", "power_after_w"),
        [(str(time_ms), str(power_w)) for time_ms, power_w in power_changes(log)],
    )
    _assert_rows(
        folder / "outcomes.csv",
        ("job_id", "finish_ms"),
        [
            (str(observation.job_id), str(observation.finish_ms or ""))
            for observation in sorted(observations, key=lambda o: o.job_id)
        ],
    )

    metrics = run_metrics(
        inputs.jobs,
        inputs.tenants,
        inputs.events,
        inputs.horizon_ms,
        reference,
        log,
        observations,
    )
    _assert_rows(
        folder / "tenants.csv",
        (
            "tenant",
            "quota_gpus",
            "direct_gpu_ms",
            "direct_per_quota_ms",
            "ledger_gpu_ms",
            "ledger_debt_ms",
        ),
        [
            (
                tenant.tenant,
                str(tenant.quota_gpus),
                str(metrics.direct_gpu_ms[tenant.tenant]),
                str(metrics.direct_per_quota_ms[tenant.tenant]),
                str(metrics.ledger_gpu_ms[tenant.tenant]),
                str(metrics.ledger_debt_ms[tenant.tenant]),
            )
            for tenant in inputs.tenants
        ],
    )
    header, rows = _read(folder / "metrics.csv")
    assert header == ("name", "key", "value")
    expected = {(name, key): Fraction(value) for name, key, value in rows}
    assert len(expected) == len(rows), "metrics.csv repeats a (name, key) pair"
    assert _metric_values(metrics) == expected


def _attribute(
    toy: str, policy: ToyPolicy, placebos: int, shakes: int = 0
) -> tuple[EngineInputs, AttributionResult]:
    inputs = TOYS[toy][0]()
    result = run_attribution(
        inputs,
        _policy(policy),
        window_ms=TOY_WINDOW_MS,
        placebos=placebos,
        shakes=shakes,
        root_seed=0,
    )
    return inputs, result


@pytest.mark.parametrize(("toy", "policy"), CASES)
def test_toy_reproduces_the_attribution_oracle(toy: str, policy: ToyPolicy) -> None:
    _, result = _attribute(toy, policy, placebos=0)
    _assert_rows(
        GOLDEN / toy / policy.label / "attribution.csv",
        (
            "event_id",
            "job_id",
            "window_end_ms",
            "attributed_ms",
            "direct_ms",
            "indirect_ms",
            "residual_ms",
        ),
        [
            tuple(
                str(value)
                for value in (
                    r.event_id,
                    r.job_id,
                    r.window_end_ms,
                    r.attributed_ms,
                    r.direct_ms,
                    r.indirect_ms,
                    r.residual_ms,
                )
            )
            for r in result.attributions
        ],
    )


DEFAULT_WINDOW_ENDS = {
    "toy1": {1: 1_000 * MINUTE_MS},
    "toy2": {1: 170 * MINUTE_MS, 2: 290 * MINUTE_MS, 3: 1_200 * MINUTE_MS},
    "toy3": {1: 121 * MINUTE_MS, 2: 600 * MINUTE_MS},
}
"""Window ends under the default window, to the next notice or the horizon, by hand.

Toy 1's window runs to H = 1,000 min instead of 830, and Toy 2's last window to H = 1,200
min instead of 1,080; Toy 3's windows already end at the next notice and at H. After the
12-hour ends no job of these toys waits in either branch, so every value is unchanged.
"""


@pytest.mark.parametrize(("toy", "policy"), CASES)
def test_the_default_window_keeps_the_oracle_values_with_later_ends(
    toy: str, policy: ToyPolicy
) -> None:
    inputs = TOYS[toy][0]()
    result = run_attribution(inputs, _policy(policy), root_seed=0)
    _, rows = _read(GOLDEN / toy / policy.label / "attribution.csv")
    ends = DEFAULT_WINDOW_ENDS[toy]
    expected = [(row[0], row[1], str(ends[int(row[0])]), *row[3:]) for row in rows]
    actual = [
        tuple(
            str(value)
            for value in (
                r.event_id,
                r.job_id,
                r.window_end_ms,
                r.attributed_ms,
                r.direct_ms,
                r.indirect_ms,
                r.residual_ms,
            )
        )
        for r in result.attributions
    ]
    assert actual == expected
    assert all(not item.window.clipped for item in result.windows)


@pytest.mark.parametrize(("toy", "policy"), CASES)
def test_toy_reproduces_the_placebo_floors(toy: str, policy: ToyPolicy) -> None:
    inputs, result = _attribute(toy, policy, placebos=19, shakes=19)
    pairs = {
        (item.window.event_id, tenant): count
        for item in result.windows
        for tenant, count in item.eligible_pairs
    }
    shaken_pairs = {
        (item.window.event_id, tenant): count
        for item in result.windows
        for tenant, count in item.shaken_pairs
    }
    plan = tuple(item.window for item in result.windows)
    tests = tenant_tests(inputs.jobs, inputs.tenants, plan, result.attributions, result.placebos)
    shaken = {
        (test.event_id, test.tenant): test
        for test in shaken_tests(
            inputs.jobs, inputs.tenants, plan, result.attributions, result.shakes
        )
    }
    _assert_rows(
        GOLDEN / toy / policy.label / "floors.csv",
        (
            "event_id",
            "tenant",
            "eligible_pairs",
            "placebo_count",
            "floor_gpu_ms",
            "testable",
            "gated_in",
            "shaken_pairs",
            "shake_count",
            "same_sign",
            "sign_p",
            "shaken_testable",
            "shaken_gated_in",
        ),
        [
            (
                str(test.event_id),
                test.tenant,
                str(pairs[(test.event_id, test.tenant)]),
                str(test.placebo_count),
                "" if test.floor_gpu_ms is None else str(test.floor_gpu_ms),
                str(test.testable).lower(),
                str(test.gated_in).lower(),
                str(shaken_pairs[(test.event_id, test.tenant)]),
                str(shaken[(test.event_id, test.tenant)].shake_count),
                str(shaken[(test.event_id, test.tenant)].same_sign),
                _text_or_blank(shaken[(test.event_id, test.tenant)].p_value),
                str(shaken[(test.event_id, test.tenant)].testable).lower(),
                str(shaken[(test.event_id, test.tenant)].gated_in).lower(),
            )
            for test in tests
        ],
    )


def _text_or_blank(value: object) -> str:
    return "" if value is None else str(value)


def test_every_golden_folder_has_a_case() -> None:
    folders = {f"{path.parent.name}/{path.name}" for path in GOLDEN.glob("*/*") if path.is_dir()}
    assert folders == {case.id for case in CASES}
    for folder in folders:
        assert {path.name for path in (GOLDEN / folder).iterdir()} == {
            "transitions.csv",
            "charges.csv",
            "power.csv",
            "outcomes.csv",
            "tenants.csv",
            "metrics.csv",
            "attribution.csv",
            "floors.csv",
        }
