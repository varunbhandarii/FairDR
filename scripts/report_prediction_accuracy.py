"""Report prediction accuracy for every workload prediction scenario of one seed.

For each scenario (five log-normal levels, the same with early termination, and the
heavy-tail mixture with and without early termination) it gives the relative RMSE and the
exact share of jobs whose prediction is within 100 percent of the true service.
"""

import argparse
import csv
from pathlib import Path

from fairdr.config import PREDICTION_ERROR_LEVELS, WorkloadConfig
from fairdr.workload.attributes import prediction_accuracy, scenario_predicted_service_ms

SCENARIOS = (
    *(WorkloadConfig(prediction_error=level) for level in PREDICTION_ERROR_LEVELS),
    *(
        WorkloadConfig(prediction_error=level, early_termination=True)
        for level in PREDICTION_ERROR_LEVELS
    ),
    WorkloadConfig(heavy_tail=True),
    WorkloadConfig(heavy_tail=True, early_termination=True),
)


def report(
    workload: Path, seed: int, scenarios: tuple[WorkloadConfig, ...] = SCENARIOS
) -> list[dict[str, object]]:
    with workload.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"job_id", "service_ms", "state"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError("Workload missing job_id, service_ms or state")
        jobs = [(int(row["job_id"]), int(row["service_ms"]), row["state"]) for row in reader]
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        accuracy = prediction_accuracy(
            (service, scenario_predicted_service_ms(job_id, service, seed, scenario, state))
            for job_id, service, state in jobs
        )
        share = accuracy.within_100_percent
        rows.append(
            {
                "seed": seed,
                "prediction_error": str(scenario.prediction_error),
                "heavy_tail": scenario.heavy_tail,
                "early_termination": scenario.early_termination,
                "jobs": accuracy.jobs,
                "relative_rmse": accuracy.relative_rmse,
                "within_100_percent": f"{share.numerator}/{share.denominator}",
            }
        )
    return rows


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
        numerator, denominator = map(int, str(row["within_100_percent"]).split("/"))
        print(
            f"seed={row['seed']} error={row['prediction_error']} heavy_tail={row['heavy_tail']} "
            f"early_termination={row['early_termination']} jobs={row['jobs']} "
            f"relative_rmse={row['relative_rmse']:.4f} within_100%={numerator / denominator:.4f}"
        )


if __name__ == "__main__":
    main()
