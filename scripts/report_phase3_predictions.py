"""Report deterministic D28 prediction accuracy for each supported error level.

The report describes the *current* injector implementation; it does not validate
an unratified heavy-tail mixture or early-termination distribution.
"""

import argparse
import csv
from pathlib import Path

from fairdr.workload.attributes import (
    PREDICTION_LEVELS,
    phase3_predicted_service_ms,
    within_100_percent_share,
)


def report(workload: Path, seed: int) -> list[dict[str, int | float]]:
    with workload.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"job_id", "service_ms", "state"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Workload missing job_id, service_ms or state")
        jobs = [(int(row["job_id"]), int(row["service_ms"]), row["state"]) for row in reader]
    if not jobs or any(service <= 0 for _, service, _ in jobs):
        raise ValueError("Expected nonempty workload with positive service durations")
    results = []
    for level in PREDICTION_LEVELS:
        pairs = [
            (service, phase3_predicted_service_ms(job_id, service, seed, level, state))
            for job_id, service, state in jobs
        ]
        results.append(
            {
                "seed": seed,
                "error_percent": level,
                "jobs": len(pairs),
                "within_100_percent_share": within_100_percent_share(pairs),
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workload", type=Path, default=Path("data/interim/venus_full.csv"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    rows = report(args.workload, args.seed)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(
            f"seed={row['seed']} level={row['error_percent']}% jobs={row['jobs']} "
            f"within_100%={row['within_100_percent_share']:.4f}"
        )


if __name__ == "__main__":
    main()
