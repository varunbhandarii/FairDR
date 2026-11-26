"""Seeded input shaking of new arrivals (Tsafrir, Ouaknine and Feitelson, MASCOTS 2007).

A run's root seed moves about 10 percent of the jobs that arrive inside the window by 1 to
5 whole minutes, earlier or later, so replicate seeds sample the incidental arrival timing
that the recorded trace fixes. The draws are keyed by job on stream ``workload.shake``:

- index 0, uniform on ``[0, 9]``: the job moves when the value is 0;
- index 1, uniform on ``[1, 5]``: the shift in whole minutes;
- index 2, uniform on ``[0, 1]``: 1 moves the job later, 0 earlier.

Jobs carried over into the window (running or queued at time zero) never move, and a moved
job stays inside ``[FIRST_NEW_ARRIVAL_MS, horizon_ms - 1]``. Every value is a pure function
of the root seed and the job ID, so the shake does not depend on row order and enabling it
leaves every other stream's draws unchanged. The dispatcher's runtime estimates keep the
recorded history, keyed by job ID; it is not recomputed for the shaken times.
"""

from dataclasses import replace

from fairdr.rng import DrawKey, uniform_int
from fairdr.workload.api import FIRST_NEW_ARRIVAL_MS

SHAKE_STREAM = "workload.shake"
MINUTE_MS = 60_000


def arrival_shift_ms(job_id: int, root_seed: int) -> int:
    """The job's signed shift before clamping: 0 unless selected, else 1 to 5 minutes.

    Selection, minutes and sign are draws 0, 1 and 2 of ``DrawKey(root_seed,
    "workload.shake", f"job:{job_id}")``.
    """
    key = DrawKey(root_seed, SHAKE_STREAM, f"job:{job_id}")
    if uniform_int(key, 0, 9) != 0:
        return 0
    minutes = uniform_int(replace(key, draw_index=1), 1, 5)
    later = uniform_int(replace(key, draw_index=2), 0, 1) == 1
    return (minutes if later else -minutes) * MINUTE_MS


def shaken_submit_ms(job_id: int, submit_ms: int, root_seed: int, horizon_ms: int) -> int:
    """The job's submit time after shaking.

    Only new arrivals, submitted in ``[FIRST_NEW_ARRIVAL_MS, horizon_ms)``, move, and they
    stay inside ``[FIRST_NEW_ARRIVAL_MS, horizon_ms - 1]``. Carry-over jobs keep their 0 or
    1 ms entry, and a job submitted at or after the horizon is left unchanged for the engine
    to reject, as it would without the shake.
    """
    if not FIRST_NEW_ARRIVAL_MS <= submit_ms < horizon_ms:
        return submit_ms
    moved = submit_ms + arrival_shift_ms(job_id, root_seed)
    return min(max(moved, FIRST_NEW_ARRIVAL_MS), horizon_ms - 1)
