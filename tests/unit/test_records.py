import re

import pytest

from fairdr.model.records import (
    JOB_STATE_CHANGES,
    REASON_KIND,
    JobState,
    Perturbation,
    TransitionKind,
    TransitionReason,
    TransitionRecord,
)

S = JobState
STATE_MACHINE = {
    (S.NOT_ARRIVED, S.QUEUED),
    (S.QUEUED, S.RUNNING),
    (S.QUEUED, S.DEFERRED),
    (S.DEFERRED, S.QUEUED),
    (S.RUNNING, S.CHECKPOINTING),
    (S.CHECKPOINTING, S.RUNNING),
    (S.RUNNING, S.PAUSED),
    (S.CHECKPOINTING, S.PAUSED),
    (S.PAUSED, S.RESTORING),
    (S.RESTORING, S.RUNNING),
    (S.RESTORING, S.PAUSED),
    (S.RUNNING, S.DONE),
}


def record(
    kind: TransitionKind,
    reason: TransitionReason,
    before: JobState | None = None,
    after: JobState | None = None,
) -> TransitionRecord:
    return TransitionRecord(
        record_id=0,
        time_ms=0,
        kind=kind,
        event_seq=0,
        job_id=1,
        tenant="A",
        node_id=None,
        cause_event_id=None,
        state_before=before,
        state_after=after,
        reason=reason,
        allocation_before=(),
        allocation_after=(),
        power_before_w=0,
        power_after_w=0,
        cap_w=None,
        progress_before_ms=None,
        progress_after_ms=None,
        saved_progress_ms=None,
    )


def test_every_reason_has_exactly_one_kind_and_every_kind_is_used() -> None:
    assert set(REASON_KIND) == set(TransitionReason)
    assert set(REASON_KIND.values()) == set(TransitionKind)


def test_vocabulary_values_are_unique_snake_case() -> None:
    for vocabulary in (TransitionKind, TransitionReason):
        values = [member.value for member in vocabulary]
        assert len(values) == len(set(values))
        assert all(re.fullmatch(r"[a-z][a-z_]*", value) for value in values)


def test_job_state_reasons_cover_exactly_the_state_machine() -> None:
    job_reasons = {r for r, kind in REASON_KIND.items() if kind is TransitionKind.JOB_STATE}
    assert set(JOB_STATE_CHANGES) == job_reasons
    assert set().union(*JOB_STATE_CHANGES.values()) == STATE_MACHINE


def test_records_accept_allowed_changes() -> None:
    for reason, pairs in JOB_STATE_CHANGES.items():
        for before, after in pairs:
            record(TransitionKind.JOB_STATE, reason, before, after)
    record(TransitionKind.PLAN, TransitionReason.PLAN_CREATED)


@pytest.mark.parametrize(
    ("kind", "reason", "before", "after"),
    [
        (TransitionKind.PLAN, TransitionReason.ADMITTED, S.QUEUED, S.RUNNING),
        (TransitionKind.JOB_STATE, TransitionReason.ADMITTED, S.QUEUED, S.DEFERRED),
        (TransitionKind.JOB_STATE, TransitionReason.COMPLETED, None, None),
        (TransitionKind.CAP, TransitionReason.CAP_STARTED, S.RUNNING, S.RUNNING),
    ],
)
def test_records_reject_mismatched_kind_reason_or_states(
    kind: TransitionKind,
    reason: TransitionReason,
    before: JobState | None,
    after: JobState | None,
) -> None:
    with pytest.raises(ValueError):
        record(kind, reason, before, after)


def test_holds_start_at_the_fork_unless_offsets_are_given() -> None:
    at_fork = Perturbation((3,), 1_000, "execution_hold")
    assert at_fork.start_offsets_ms == ()
    staggered = Perturbation((3, 5), 1_000, "execution_hold", start_offsets_ms=(0, 300_000))
    assert staggered.start_offsets_ms == (0, 300_000)


@pytest.mark.parametrize(
    ("job_ids", "duration_ms", "offsets"),
    [
        ((3, 5), 1_000, (0,)),  # fewer offsets than held jobs
        ((3,), 1_000, (0, 1, 2)),  # more offsets than held jobs
        ((3,), 1_000, (-300_000,)),  # a negative offset
        ((3,), 1_000, (1.5,)),  # a non-integer offset
        ((3,), 1_000, (True,)),  # a boolean is not an offset
        ((3, 3), 1_000, (0, 300_000)),  # the same job held twice
        ((), 1_000, ()),  # nothing held
        (("3",), 1_000, ()),  # a non-integer job ID
        ((3,), 0, ()),  # a zero-length hold
        ((3,), -1_000, ()),  # a negative hold
        ((3,), 1_000.0, ()),  # a non-integer hold length
    ],
)
def test_holds_reject_malformed_shapes(
    job_ids: tuple[object, ...], duration_ms: object, offsets: tuple[object, ...]
) -> None:
    with pytest.raises(ValueError):
        Perturbation(job_ids, duration_ms, "execution_hold", offsets)  # type: ignore[arg-type]


def test_holds_reject_an_unknown_kind() -> None:
    with pytest.raises(ValueError):
        Perturbation((3,), 1_000, "pause")  # type: ignore[arg-type]
