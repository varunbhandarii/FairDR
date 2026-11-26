"""Seeded arrival shaking: the keyed rule, materialization, order, identity, sweeps and forks.

At root seed 0 the draws select jobs 1 (5 minutes later), 22 (2 minutes later), 31
(2 minutes earlier) and 33 (3 minutes earlier) among IDs 1 to 40; the slices below place
those jobs so that each case is exercised.
"""

import csv
import hashlib
import json
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from fairdr.config import RunConfig, SweepConfig, WorkloadConfig
from fairdr.core import engine
from fairdr.experiments import single, sweep
from fairdr.experiments.attribution import run_attribution
from fairdr.experiments.headline import find_reference
from fairdr.experiments.identity import canonical_config, make_run_identity, sweep_digest
from fairdr.experiments.inputs import build_engine_inputs, build_policy
from fairdr.metrics.stored import StoredRun
from fairdr.model.inputs import CurtailmentEvent, JobSpec
from fairdr.model.records import SimRecords
from fairdr.rng import DrawKey, uniform_int
from fairdr.workload.adapter import FIRST_NEW_ARRIVAL_MS, HeliosSliceAdapter
from fairdr.workload.estimates import history_path
from fairdr.workload.shake import MINUTE_MS, SHAKE_STREAM, arrival_shift_ms, shaken_submit_ms

COMMIT = "a" * 40
LOCK = b"lock"
HORIZON_MS = 40_000_000
COLUMNS = "job_id,tenant,user,submit_ms,service_ms,gpus,recorded_nodes,carry_over,state"

# --------------------------------------------------------------------------- the keyed rule

# (job ID, (index 0, index 1, index 2), signed shift) at root seed 0 on workload.shake.
GOLDEN = [
    (1, (0, 5, 1), 5 * MINUTE_MS),
    (2, (1, 2, 1), 0),
    (3, (6, 2, 0), 0),
    (31, (0, 2, 0), -2 * MINUTE_MS),
]


@pytest.mark.parametrize(("job_id", "draws", "shift"), GOLDEN)
def test_golden_vectors(job_id: int, draws: tuple[int, int, int], shift: int) -> None:
    assert SHAKE_STREAM == "workload.shake"
    bounds = ((0, 9), (1, 5), (0, 1))
    values = tuple(
        uniform_int(DrawKey(0, "workload.shake", f"job:{job_id}", index), low, high)
        for index, (low, high) in enumerate(bounds)
    )
    assert values == draws
    assert arrival_shift_ms(job_id, 0) == shift


def reference_submit_ms(job_id: int, submit_ms: int, root_seed: int, horizon_ms: int) -> int:
    """An independent reading of the rule, straight from its specification."""
    if submit_ms < FIRST_NEW_ARRIVAL_MS or submit_ms >= horizon_ms:
        return submit_ms

    def draw(index: int, low: int, high: int) -> int:
        return uniform_int(DrawKey(root_seed, "workload.shake", f"job:{job_id}", index), low, high)

    if draw(0, 0, 9) != 0:
        return submit_ms
    sign = 1 if draw(2, 0, 1) == 1 else -1
    moved = submit_ms + sign * draw(1, 1, 5) * 60_000
    return min(max(moved, FIRST_NEW_ARRIVAL_MS), horizon_ms - 1)


@given(
    job_id=st.integers(0, 10**9),
    root_seed=st.integers(0, 2**63),
    horizon_ms=st.integers(2, 10**10),
    position=st.integers(0, 10**10),
)
def test_shifts_are_whole_minutes_and_clamped(
    job_id: int, root_seed: int, horizon_ms: int, position: int
) -> None:
    submit_ms = position % (horizon_ms + 2_000)
    shift = arrival_shift_ms(job_id, root_seed)
    assert shift == 0 or (shift % MINUTE_MS == 0 and 1 <= abs(shift) // MINUTE_MS <= 5)
    shaken = shaken_submit_ms(job_id, submit_ms, root_seed, horizon_ms)
    assert shaken == reference_submit_ms(job_id, submit_ms, root_seed, horizon_ms)
    if FIRST_NEW_ARRIVAL_MS <= submit_ms < horizon_ms:
        assert FIRST_NEW_ARRIVAL_MS <= shaken <= horizon_ms - 1
        if FIRST_NEW_ARRIVAL_MS < shaken < horizon_ms - 1:
            assert shaken - submit_ms == shift
    else:
        assert shaken == submit_ms


@given(job_id=st.integers(0, 10**9), root_seed=st.integers(0, 2**63))
def test_carry_over_jobs_never_move(job_id: int, root_seed: int) -> None:
    for submit_ms in (0, 1, FIRST_NEW_ARRIVAL_MS - 1):
        assert shaken_submit_ms(job_id, submit_ms, root_seed, HORIZON_MS) == submit_ms


def test_about_ten_percent_of_jobs_are_selected() -> None:
    shifts = [arrival_shift_ms(job_id, 0) for job_id in range(100_000)]
    moved = [shift for shift in shifts if shift]
    assert len(moved) == 10_008
    minutes = {value: sum(abs(s) == value * MINUTE_MS for s in moved) for value in range(1, 6)}
    assert all(1_850 <= count <= 2_150 for count in minutes.values())
    assert 4_850 <= sum(shift > 0 for shift in moved) <= 5_150
    for seed in (1, 7):
        assert 9_700 <= sum(arrival_shift_ms(job_id, seed) != 0 for job_id in range(100_000))
        assert sum(arrival_shift_ms(job_id, seed) != 0 for job_id in range(100_000)) <= 10_300


# --------------------------------------------------------------------------- materialization


def slice_rows() -> list[str]:
    """Carry-over jobs 1 and 31 (selected if they were new), new arrivals 2 to 40 otherwise;
    job 33 moves earlier past the first new arrival time and job 22 later past the horizon."""
    rows = ["1,A,u,0,9000000,1,1,true,RUNNING", "31,A,v,1,800000,1,1,true,COMPLETED"]
    for job_id in range(2, 41):
        if job_id == 31:
            continue
        submit = {33: 61_000, 22: HORIZON_MS - 30_000}.get(job_id, 60_000 * job_id)
        state = "CANCELLED" if job_id % 7 == 0 else "COMPLETED"
        rows.append(f"{job_id},{'AB'[job_id % 2]},u{job_id % 3},{submit},500000,1,1,false,{state}")
    return rows


def history_rows() -> list[str]:
    rows = ["1,3600000,", "31,0,700000"]
    rows += [f"{j},0,{100_000 * j}" for j in range(2, 41) if j != 31]
    return rows


def write_slice(folder: Path, rows: list[str], history: list[str] | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "slice.csv"
    path.write_text("\n".join([COLUMNS, *rows]) + "\n", encoding="utf-8", newline="")
    if history is not None:
        lines = ["job_id,elapsed_ms,user_history_ms", *history]
        history_path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="")
    return path


def run_config(dispatch: str = "easy", **workload: Any) -> RunConfig:
    return RunConfig.model_validate(
        {
            "workload_path": "slice.csv",
            "topology": {
                "tenants": [
                    {"tenant": "A", "quota_gpus": 8, "node_ids": [0]},
                    {"tenant": "B", "quota_gpus": 8, "node_ids": [1]},
                ]
            },
            "power": {"drain_empty_nodes": False},
            "checkpoint": {"interval_ms": None},
            "engine": {"dispatch": dispatch},
            "workload": workload,
            "horizon_ms": HORIZON_MS,
        }
    )


def load(path: Path, config: RunConfig, root_seed: int = 0) -> tuple[JobSpec, ...]:
    return HeliosSliceAdapter.for_config(config).load(path, root_seed=root_seed)


def recorded_submits(path: Path) -> dict[int, int]:
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(row["job_id"]): int(row["submit_ms"]) for row in csv.DictReader(stream)}


def test_only_new_arrivals_move_by_the_keyed_rule(tmp_path: Path) -> None:
    path = write_slice(tmp_path, slice_rows(), history_rows())
    jobs = {job.job_id: job for job in load(path, run_config(arrival_shake=True))}
    recorded = recorded_submits(path)
    assert jobs[1].submit_ms == 0 and jobs[31].submit_ms == 1
    for job_id, job in jobs.items():
        assert job.submit_ms == shaken_submit_ms(job_id, recorded[job_id], 0, HORIZON_MS)
    moved = {job_id for job_id, job in jobs.items() if job.submit_ms != recorded[job_id]}
    assert moved == {22, 33}
    assert jobs[33].submit_ms == FIRST_NEW_ARRIVAL_MS
    assert jobs[22].submit_ms == HORIZON_MS - 1
    # Seed 1 selects other jobs, again only among the new arrivals.
    seed_one = {job.job_id: job.submit_ms for job in load(path, run_config(arrival_shake=True), 1)}
    moved_one = {job_id for job_id, submit in seed_one.items() if submit != recorded[job_id]}
    assert moved_one == {
        j for j in recorded if recorded[j] >= FIRST_NEW_ARRIVAL_MS and arrival_shift_ms(j, 1)
    }
    assert moved_one and moved_one != moved


def test_enabling_the_shake_changes_no_other_stream(tmp_path: Path) -> None:
    path = write_slice(tmp_path, slice_rows(), history_rows())
    settings = {"prediction_error": "0.25", "early_termination": True}
    plain = load(path, run_config(**settings), 3)
    shaken = load(path, run_config(**settings, arrival_shake=True), 3)
    assert [job.job_id for job in plain] == [job.job_id for job in shaken]
    for before, after in zip(plain, shaken, strict=True):
        assert {**asdict(before), "submit_ms": 0} == {**asdict(after), "submit_ms": 0}
    assert [job.submit_ms for job in plain] != [job.submit_ms for job in shaken]
    # The runtime estimates still come from the recorded history, by job ID.
    assert {job.scheduler_estimate_ms for job in shaken} != {None}
    tiers = load(path, run_config(heavy_tail=True, arrival_shake=True), 3)
    assert [job.priority_tier for job in tiers] == [job.priority_tier for job in plain]


def test_default_off_materializes_byte_identical_jobs(tmp_path: Path) -> None:
    path = write_slice(tmp_path, slice_rows(), history_rows())
    default = load(path, run_config())
    spelled = load(path, run_config(arrival_shake=False))
    without_horizon = HeliosSliceAdapter(
        {"A": 8, "B": 8}, run_config().checkpoint, require_history=True
    ).load(path, root_seed=0)
    assert pickle.dumps(default) == pickle.dumps(spelled) == pickle.dumps(without_horizon)
    assert {job.job_id: job.submit_ms for job in default} == recorded_submits(path)


def test_the_shake_is_deterministic_and_independent_of_row_order(tmp_path: Path) -> None:
    config = run_config(arrival_shake=True)
    forward = write_slice(tmp_path / "forward", slice_rows(), history_rows())
    reverse = write_slice(tmp_path / "reverse", slice_rows()[::-1], history_rows()[::-1])
    first = load(forward, config, 5)
    assert load(forward, config, 5) == first
    assert {job.job_id: job for job in load(reverse, config, 5)} == {
        job.job_id: job for job in first
    }


def test_the_shake_needs_the_run_horizon() -> None:
    with pytest.raises(ValueError, match="horizon"):
        HeliosSliceAdapter(workload=WorkloadConfig(arrival_shake=True))
    with pytest.raises(ValueError, match="horizon"):
        HeliosSliceAdapter(horizon_ms=0)


# ------------------------------------------------------------------------------------ order

PAIR = ["1,A,u,120000,1000000,8,1,false,COMPLETED", "2,A,u,150000,1000000,8,1,false,COMPLETED"]
PAIR_HISTORY = ["1,0,1000000", "2,0,1000000"]


@pytest.mark.parametrize("dispatch", ["fifo", "easy"])
def test_shaken_jobs_dispatch_in_the_order_of_their_new_submit_times(
    tmp_path: Path, dispatch: str
) -> None:
    path = write_slice(tmp_path, PAIR, PAIR_HISTORY)
    starts = {}
    for shake in (False, True):
        config = run_config(dispatch, arrival_shake=shake)
        inputs = build_engine_inputs(config, load(path, config), ())
        sim = engine.create_sim(inputs, build_policy(config, inputs.tenants, 0, inputs.events))
        engine.run_until(sim, HORIZON_MS)
        starts[shake] = {obs.job_id: obs.first_start_ms for obs in engine.observe_jobs(sim)}
        order = [job.job_id for job in inputs.jobs]
        assert order == ([2, 1] if shake else [1, 2])
    # Seed 0 moves job 1 five minutes later, behind job 2, which then runs first.
    assert starts[False] == {1: 120_000, 2: 1_120_000}
    assert starts[True] == {2: 150_000, 1: 1_150_000}


# --------------------------------------------------------------------------------- identity

BASE: dict[str, Any] = {
    "topology": {"tenants": [{"tenant": "A", "quota_gpus": 8, "node_ids": [0]}]}
}
EASY: dict[str, Any] = {**BASE, "engine": {"dispatch": "easy"}}
EVENT = {"event_id": 1, "notice_ms": 0, "start_ms": 1, "end_ms": 2, "target_w": 0}
# Run identities computed before arrival shaking existed; EASY runs read history "c" * 64.
PINNED_RUN_IDS: list[tuple[dict[str, Any], str]] = [
    (BASE, "a1ca849922d63f6a3b1eeea290e61b2abe14c1ce72b6c54d041cab5108f9823b"),
    (
        {**BASE, "workload": {"prediction_error": "0.25"}},
        "d4cbf4c6a6b183ca28d896f0d50c7c72999ae0ddc569efb59af5263f1224c697",
    ),
    (EASY, "eecfc525e8adf483a25ca6c073e52f1889b932da0360e1cd45c897f99b435e24"),
    (
        {**EASY, "workload": {"scheduler_estimate": "recorded", "early_termination": True}},
        "fc0004a5b760d2ddf2fa9e70ac05dd8fa932d288a31206553eb8900bcfed23a8",
    ),
    (
        {**EASY, "events": [EVENT], "attribution": {"window_ms": 43_200_000}},
        "956299b0d48d5f55aa9a1bb207a8b7807414c5b59d0f331863bee8bfd9a12f6f",
    ),
]
PINNED_SWEEPS: list[tuple[dict[str, Any], str]] = [
    (
        {"base": BASE, "seeds": [0], "grid": {"workload.prediction_error": ["0", "0.25"]}},
        "acc3b963abeb2008cd7e3cfdc6a15a8529d12cf75fd4f6d5c8d5e5e6492de05c",
    ),
    (
        {"base": EASY, "seeds": [0, 1], "grid": {"policy.name": ["fairdr", "throughput-greedy"]}},
        "682bd316b4574ae1f2ac62fadd72148011b3e684ec51695ae8c071c3cbc20ce6",
    ),
]


def with_shake(document: dict[str, Any], value: bool) -> dict[str, Any]:
    return {**document, "workload": {**document.get("workload", {}), "arrival_shake": value}}


def run_id(document: dict[str, Any]) -> str:
    config = RunConfig.model_validate(document)
    history = "c" * 64 if config.reads_scheduler_history else None
    return make_run_identity(
        config, git_commit=COMMIT, lockfile=LOCK, inputs_sha256="b" * 64, history_sha256=history
    ).run_id


@pytest.mark.parametrize(("document", "pinned"), PINNED_RUN_IDS)
def test_default_off_keeps_every_pinned_run_identity(document: dict[str, Any], pinned: str) -> None:
    assert run_id(document) == pinned
    assert run_id(with_shake(document, False)) == pinned
    assert b"arrival_shake" not in canonical_config(RunConfig.model_validate(document))


@pytest.mark.parametrize(("document", "pinned"), PINNED_SWEEPS)
def test_default_off_keeps_every_pinned_sweep_digest(document: dict[str, Any], pinned: str) -> None:
    assert sweep_digest(SweepConfig.model_validate(document)) == pinned
    spelled = {**document, "base": with_shake(document["base"], False)}
    assert sweep_digest(SweepConfig.model_validate(spelled)) == pinned
    shaken = {**document, "base": with_shake(document["base"], True)}
    assert sweep_digest(SweepConfig.model_validate(shaken)) != pinned


@pytest.mark.parametrize(("document", "pinned"), PINNED_RUN_IDS)
def test_enabling_the_shake_changes_the_run_identity(document: dict[str, Any], pinned: str) -> None:
    shaken = with_shake(document, True)
    assert run_id(shaken) != pinned
    assert b'"arrival_shake":true' in canonical_config(RunConfig.model_validate(shaken))


# ----------------------------------------------------------------------------------- sweeps

# Seed 0 moves job 1 to 600 s, job 31 to 580 s and job 22 to 1,020 s, around the first
# event's notice; seed 1 moves none of them.
FORK_SLICE = [
    "2,A,u,0,4000000,4,1,true,COMPLETED",
    "3,B,u,0,6000000,8,1,true,COMPLETED",
    "1,A,u,300000,3000000,4,1,false,COMPLETED",
    "31,B,u,700000,500000,2,1,false,COMPLETED",
    "22,A,u,900000,2000000,4,1,false,COMPLETED",
]
EVENTS = [{"event_id": 1, "notice_ms": 600_000, "start_ms": 1_200_000, "end_ms": 2_400_000}]


def fork_config(shake: bool, root_seed: int = 0) -> RunConfig:
    document = run_config("fifo", arrival_shake=shake).model_dump(mode="json")
    document["policy"] = {"name": "throughput-greedy"}
    document["events"] = [{**EVENTS[0], "target_w": 2_400}]
    document["root_seed"] = root_seed
    return RunConfig.model_validate(document)


@pytest.fixture
def data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    write_slice(root, FORK_SLICE)
    monkeypatch.setattr(sweep, "checkout", lambda: (root, COMMIT, LOCK))
    return root


def test_the_shake_is_a_sweep_axis_and_a_sweep_base_setting() -> None:
    base = fork_config(False)
    grid = SweepConfig.model_validate(
        {"base": base, "seeds": [0, 1], "grid": {"workload.arrival_shake": [False, True]}}
    )
    runs = grid.expand()
    assert [(run.root_seed, run.workload.arrival_shake) for run in runs] == [
        (0, False),
        (0, True),
        (1, False),
        (1, True),
    ]
    ids = {run_id(run.model_dump(mode="json")) for run in runs}
    assert len(ids) == 4
    shaken_base = SweepConfig.model_validate({"base": fork_config(True), "seeds": [0, 1]})
    assert all(run.workload.arrival_shake for run in shaken_base.expand())


def test_a_shaken_sweep_runs_reproducibly(data: Path, tmp_path: Path) -> None:
    from fairdr.experiments.sweep import Attribution, run_sweep

    plan = SweepConfig.model_validate(
        {
            "base": fork_config(False),
            "seeds": [0],
            "grid": {"workload.arrival_shake": [False, True]},
        }
    )
    digests = []
    for name in ("first", "second"):
        index = run_sweep(
            plan, tmp_path / name, workers=1, data_root=data, attribution=Attribution(2, 2)
        )
        found = {}
        for folder in sorted(path for path in index.parent.iterdir() if path.is_dir()):
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            shake = manifest["configuration"]["workload"]["arrival_shake"]
            found[shake] = (manifest["final_digest"], (folder / "windows.csv").read_bytes())
        digests.append(found)
    assert digests[0] == digests[1]
    assert digests[0][True][0] != digests[0][False][0]


def test_prepared_runs_bind_jobs_to_the_configured_shake(data: Path) -> None:
    path = data / "slice.csv"
    provenance = single.Provenance(COMMIT, LOCK, path.read_bytes())
    events = (CurtailmentEvent(**EVENTS[0], target_w=2_400),)
    for shake in (False, True):
        jobs = load(path, fork_config(shake))
        single.prepare(fork_config(shake), jobs, events, provenance=provenance)
        with pytest.raises(ValueError, match="do not match"):
            single.prepare(fork_config(not shake), jobs, events, provenance=provenance)


# ------------------------------------------------------------------------------------ forks


def attribute(path: Path, config: RunConfig) -> tuple[single.PreparedRun, Any]:
    jobs = load(path, config, config.root_seed)
    events = tuple(CurtailmentEvent(**event.model_dump()) for event in config.events)
    prepared = single.prepare(
        config, jobs, events, provenance=single.Provenance(COMMIT, LOCK, path.read_bytes())
    )
    forked = run_attribution(
        prepared.inputs,
        prepared.policy,
        window_ms=None,
        placebos=3,
        shakes=3,
        dose_placebos=3,
        root_seed=config.root_seed,
    )
    return prepared, forked


def counterfactual_digest(config: RunConfig, inputs: Any, cut_ms: int, end_ms: int) -> bytes:
    sim = engine.create_sim(
        inputs, build_policy(config, inputs.tenants, config.root_seed, inputs.events)
    )
    engine.run_until(sim, cut_ms)
    fork = engine.fork(engine.snapshot(sim), drop_event=1)
    engine.run_until(fork, end_ms)
    return engine.digest(fork)


def test_forks_of_a_shaken_run_read_the_shaken_arrivals(data: Path) -> None:
    path = data / "slice.csv"
    config = fork_config(True)
    prepared, first = attribute(path, config)
    _, second = attribute(path, config)
    assert first.final_digest == second.final_digest
    assert first.windows == second.windows
    assert first.attributions == second.attributions
    submits = {job.job_id: job.submit_ms for job in prepared.inputs.jobs}
    assert (submits[1], submits[31], submits[22]) == (600_000, 580_000, 1_020_000)
    window = first.windows[0].window
    shaken = counterfactual_digest(config, prepared.inputs, window.cut_ms, window.end_ms)
    assert first.windows[0].counterfactual_digest == shaken
    plain, unshaken = attribute(path, fork_config(False))
    recorded = counterfactual_digest(config, plain.inputs, window.cut_ms, window.end_ms)
    assert unshaken.windows[0].counterfactual_digest == recorded != shaken


# ------------------------------------------------------------------------ reference pairing


def stored(name: str, configuration: dict[str, Any], events: bool) -> StoredRun:
    if not events:
        configuration = {**configuration, "events": []}
    identity = {"run_id": name * 64, "inputs_sha256": "b" * 64}
    manifest = {"configuration": configuration, "identity": identity}
    return StoredRun(Path(name), manifest, SimRecords((), (), ()), ())


def test_a_shaken_run_pairs_only_with_a_shaken_reference() -> None:
    def document(shake: bool) -> dict[str, Any]:
        return fork_config(shake).model_dump(mode="json")

    plain = stored("a", document(False), events=False)
    shaken = stored("b", document(True), events=False)
    # A reference recorded before the setting existed has no key for it.
    recorded = document(False)
    del recorded["workload"]["arrival_shake"]
    legacy = stored("c", recorded, events=False)
    assert find_reference(stored("d", document(True), True), [plain, shaken]).path == Path("b")
    assert find_reference(stored("e", document(False), True), [shaken, legacy]).path == Path("c")
    with pytest.raises(ValueError, match="no zero-event reference"):
        find_reference(stored("f", document(True), True), [plain, legacy])


# ------------------------------------------------------------------------- the real sample

SAMPLE = Path(__file__).resolve().parents[2] / "data" / "interim" / "venus_top5_20200921.csv"


@pytest.mark.data
@pytest.mark.parametrize("seed", [0, 1])
def test_the_two_day_sample_shakes_about_ten_percent_of_its_new_arrivals(seed: int) -> None:
    if not SAMPLE.is_file() or not history_path(SAMPLE).is_file():
        pytest.skip("The two-day sample and its estimate history are not materialized")
    from fairdr.config import load_config

    scenario = Path(__file__).resolve().parents[2] / "configs/scenarios/venus_top5_2day.yaml"
    document = load_config(scenario).model_dump(mode="json")
    document.update(root_seed=seed, engine={"resume_ramp_ms": 0, "dispatch": "easy"})
    plain = RunConfig.model_validate(document)
    shaken = RunConfig.model_validate(with_shake(document, True))
    before = HeliosSliceAdapter.for_config(plain).load(SAMPLE, root_seed=seed)
    after = HeliosSliceAdapter.for_config(shaken).load(SAMPLE, root_seed=seed)
    new = [job for job in before if job.submit_ms >= FIRST_NEW_ARRIVAL_MS]
    moved = [b for b, a in zip(before, after, strict=True) if b.submit_ms != a.submit_ms]
    assert all(job.submit_ms >= FIRST_NEW_ARRIVAL_MS for job in moved)
    assert 0.05 < len(moved) / len(new) < 0.15
    raw = SAMPLE.read_bytes()
    history = history_path(SAMPLE).read_bytes()
    provenance = single.Provenance(COMMIT, LOCK, raw, history)
    prepared = single.prepare(shaken, after, (), provenance=provenance)
    recorded = single.prepare(plain, before, (), provenance=provenance)
    assert prepared.identity.run_id != recorded.identity.run_id
    assert prepared.identity.inputs_sha256 == hashlib.sha256(raw).hexdigest()
