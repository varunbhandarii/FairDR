from fairdr.workload.phase3_calendar import sweep_grid, weekday_cluster_calendar


def test_calendar_and_grid():
    events = weekday_cluster_calendar(first_weekday=1, days_in_window=26)
    assert len(events) == 6
    assert len(sweep_grid()) == 400
    assert all(a.end_ms <= b.notice_ms for a, b in zip(events, events[1:], strict=False))


def test_phase3_calendar_ten_weekday_events() -> None:
    from fairdr.workload.events import DAY_MS
    from fairdr.workload.phase3_calendar import weekday_cluster_calendar

    events = weekday_cluster_calendar(
        first_weekday=0,
        days_in_window=28,
        frequency=10,
    )

    assert len(events) == 10
    assert [event.start_ms // DAY_MS for event in events] == [0, 1, 2, 3, 4, 14, 15, 16, 17, 18]
    assert [event.event_id for event in events] == list(range(1, 11))
    assert all(
        current.notice_ms >= previous.end_ms
        for previous, current in zip(events, events[1:], strict=False)
    )


def test_phase3_calibration_uses_pre_event_power() -> None:
    from dataclasses import dataclass

    from fairdr.workload.events import EventTime, calibrate_targets

    @dataclass(frozen=True)
    class Transition:
        time_ms: int
        record_id: int
        power_after_w: int

    calendar = (
        EventTime(
            event_id=1,
            notice_ms=9000,
            start_ms=10000,
            end_ms=20000,
        ),
    )

    def reference_runner(seed: int):
        transitions = [
            Transition(5000, 1, 100000),
            Transition(10000, 2, 90000),
        ]
        return transitions, 80000, f"reference-seed-{seed}"

    results = calibrate_targets(
        calendar=calendar,
        seeds=range(2),
        reference_runner=reference_runner,
        depth_permille=250,
    )

    assert len(results) == 2
    assert [event.seed for event in results] == [0, 1]
    assert all(event.reference_power_w == 100000 for event in results)
    assert all(event.target_w == 75000 for event in results)
    assert [event.reference_run_id for event in results] == [
        "reference-seed-0",
        "reference-seed-1",
    ]


def test_phase3_calibration_rejects_incompatible_horizon(tmp_path):
    """Reject reference runs whose horizon differs from Phase 3."""
    import json

    import pytest

    from scripts.calibrate_phase3 import load_reference

    run_dir = tmp_path / "reference" / "run_001"
    run_dir.mkdir(parents=True)

    manifest = {
        "configuration": {
            "root_seed": 0,
            "events": {},
            "horizon_ms": 782508000,
        },
        "identity": {"run_id": "test-reference"},
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,100000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatible zero-event reference"):
        load_reference(
            seed=0,
            root=tmp_path / "reference",
            expected_horizon_ms=26 * 86_400_000,
        )


def test_phase3_calibration_rejects_wrong_topology(tmp_path):
    """A matching seed and horizon must not bypass topology validation."""
    import json

    import pytest

    from scripts.calibrate_phase3 import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "wrong_topology"
    run_dir.mkdir(parents=True)

    expected_configuration = {
        "workload_path": "data/interim/venus_full.csv",
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 16, "node_ids": [0, 1]}],
        },
        "policy": {"name": "throughput-greedy"},
        "power": {},
        "checkpoint": {},
        "engine": {},
    }

    actual_configuration = {
        **expected_configuration,
        "root_seed": 0,
        "horizon_ms": 26 * 86_400_000,
        "events": [],
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 8, "node_ids": [0]}],
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "configuration": actual_configuration,
                "identity": {"run_id": "wrong-topology-run"},
            }
        ),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,100000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatible zero-event reference"):
        load_reference(
            seed=0,
            root=reference_root,
            expected_horizon_ms=26 * 86_400_000,
            expected_configuration=expected_configuration,
        )


def test_phase3_calibration_rejects_wrong_workload_hash(tmp_path):
    """Reject a reference whose workload hash does not match."""
    import json

    import pytest

    from scripts.calibrate_phase3 import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "wrong_hash"
    run_dir.mkdir(parents=True)

    expected_configuration = {
        "workload_path": "data/interim/venus_full.csv",
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 16, "node_ids": [0, 1]}],
        },
        "policy": {"name": "throughput-greedy"},
        "power": {},
        "checkpoint": {},
        "engine": {},
    }

    actual_configuration = {
        **expected_configuration,
        "root_seed": 0,
        "horizon_ms": 26 * 86_400_000,
        "events": [],
    }

    manifest = {
        "configuration": actual_configuration,
        "identity": {
            "run_id": "wrong-hash-run",
            "inputs_sha256": "0" * 64,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,100000\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="compatible zero-event reference"):
        load_reference(
            seed=0,
            root=reference_root,
            expected_horizon_ms=26 * 86_400_000,
            expected_configuration=expected_configuration,
            expected_inputs_sha256="a" * 64,
        )


def test_phase3_calibration_accepts_valid_reference(tmp_path):
    """Load a reference with matching seed, horizon, config and hash."""
    import json

    from scripts.calibrate_phase3 import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "valid_reference"
    run_dir.mkdir(parents=True)

    expected_configuration = {
        "workload_path": "data/interim/venus_full.csv",
        "topology": {
            "gpus_per_node": 8,
            "tenants": [{"tenant": "tenantA", "quota_gpus": 16, "node_ids": [0, 1]}],
        },
        "policy": {"name": "throughput-greedy"},
        "power": {},
        "checkpoint": {},
        "engine": {},
    }

    manifest = {
        "configuration": {
            **expected_configuration,
            "root_seed": 0,
            "horizon_ms": 26 * 86_400_000,
            "events": [],
        },
        "identity": {
            "run_id": "valid-reference-run",
            "inputs_sha256": "a" * 64,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,95000\n2,3600000,95000,90000\n",
        encoding="utf-8",
    )

    transitions, initial_power, run_id = load_reference(
        seed=0,
        root=reference_root,
        expected_horizon_ms=26 * 86_400_000,
        expected_configuration=expected_configuration,
        expected_inputs_sha256="a" * 64,
    )

    assert initial_power == 100000
    assert run_id == "valid-reference-run"
    assert len(transitions) == 2
    assert transitions[0].power_after_w == 95000
    assert transitions[1].time_ms == 3600000
    assert transitions[1].power_after_w == 90000


def test_phase3_calibration_accepts_reference_without_expected_config(tmp_path):
    """A valid reference should load without an expected configuration."""
    import json

    from scripts.calibrate_phase3 import load_reference

    reference_root = tmp_path / "references"
    run_dir = reference_root / "valid_reference"
    run_dir.mkdir(parents=True)

    manifest = {
        "configuration": {
            "root_seed": 0,
            "events": [],
            "horizon_ms": 26 * 86_400_000,
        },
        "identity": {
            "run_id": "reference-seed-0",
            "inputs_sha256": "a" * 64,
        },
    }

    (run_dir / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    (run_dir / "transitions.csv").write_text(
        "record_id,time_ms,power_before_w,power_after_w\n1,0,100000,95000\n",
        encoding="utf-8",
    )

    transitions, initial_power, run_id = load_reference(
        seed=0,
        root=reference_root,
        expected_horizon_ms=26 * 86_400_000,
        expected_inputs_sha256="a" * 64,
    )

    assert initial_power == 100000
    assert run_id == "reference-seed-0"
    assert len(transitions) == 1
    assert transitions[0].power_after_w == 95000
