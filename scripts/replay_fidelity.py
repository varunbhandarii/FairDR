"""Compare Venus replay job starts against the original Helios trace."""

import csv
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = ROOT / "data/interim/venus_top5_20200921.csv"
ARCHIVE = ROOT / "data/raw/helios/data.zip"
OBSERVATIONS = ROOT / "data/results/reference/56d17d98ac38b258/observations.csv"


def main() -> None:

    with WORKLOAD.open(newline="", encoding="utf-8") as file:
        workload = {
            row["job_id"]: row
            for row in csv.DictReader(file)
            if row["carry_over"].lower() == "false"
        }

    with zipfile.ZipFile(ARCHIVE) as archive:
        with archive.open("data/Venus/cluster_log.csv") as file:
            original = {
                row["job_id"]: row
                for row in csv.DictReader(line.decode("utf-8-sig") for line in file)
                if row["job_id"] in workload
            }

    with OBSERVATIONS.open(newline="", encoding="utf-8") as file:
        simulated = {
            row["job_id"]: row for row in csv.DictReader(file) if row["job_id"] in workload
        }

    started = {job_id: row for job_id, row in simulated.items() if row["first_start_ms"].strip()}

    print(f"New jobs: {len(workload)}")
    print(f"Original records: {len(original)}")
    print(f"Simulation records: {len(simulated)}")
    print(f"Simulated starts: {len(started)}")
    print(f"Unstarted jobs: {len(workload) - len(started)}")
    replay_start = datetime(2020, 9, 21)

    exact_matches = 0
    start_errors_ms = []

    for job_id, observation in started.items():
        recorded_start = datetime.strptime(original[job_id]["start_time"], "%Y-%m-%d %H:%M:%S")

        recorded_ms = int((recorded_start - replay_start).total_seconds() * 1000)
        simulated_ms = int(observation["first_start_ms"])

        error_ms = simulated_ms - recorded_ms
        start_errors_ms.append(error_ms)

        if error_ms == 0:
            exact_matches += 1

    accuracy = 100 * exact_matches / len(started)

    print(f"Exact start-time matches: {exact_matches}")
    print(f"Exact start-time accuracy: {accuracy:.2f}%")
    mean_absolute_error = sum(
    abs(error) for error in start_errors_ms
) / len(start_errors_ms)

    print(f"Mean absolute start error (ms): {mean_absolute_error:.2f}")
    recorded_queues = []
    simulated_queues = []

    for job_id, observation in started.items():
        recorded_submit = datetime.strptime(original[job_id]["submit_time"], "%Y-%m-%d %H:%M:%S")
        recorded_start = datetime.strptime(original[job_id]["start_time"], "%Y-%m-%d %H:%M:%S")

        recorded_queue_ms = (recorded_start - recorded_submit).total_seconds() * 1000

        simulated_queue_ms = int(observation["first_start_ms"]) - int(workload[job_id]["submit_ms"])

        recorded_queues.append(recorded_queue_ms)
        simulated_queues.append(simulated_queue_ms)

    def percentile(values: list[float], fraction: float) -> float:
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)

    print("\nQueue-time percentile comparison:")
    print("Percentile | Recorded (ms) | Simulated (ms) | Absolute error (ms)")

    for name, fraction in [("p50", 0.50), ("p90", 0.90), ("p99", 0.99)]:
        recorded_value = percentile(recorded_queues, fraction)
        simulated_value = percentile(simulated_queues, fraction)

        print(
            f"{name} | {recorded_value:.2f} | "
            f"{simulated_value:.2f} | "
            f"{abs(simulated_value - recorded_value):.2f}"
        )

    # Two-sample Kolmogorov-Smirnov statistic.
    recorded_sorted = sorted(recorded_queues)
    simulated_sorted = sorted(simulated_queues)

    i = 0
    j = 0
    ks_statistic = 0.0

    while i < len(recorded_sorted) or j < len(simulated_sorted):
        next_recorded = recorded_sorted[i] if i < len(recorded_sorted) else float("inf")
        next_simulated = simulated_sorted[j] if j < len(simulated_sorted) else float("inf")
        threshold = min(next_recorded, next_simulated)

        while i < len(recorded_sorted) and recorded_sorted[i] <= threshold:
            i += 1

        while j < len(simulated_sorted) and simulated_sorted[j] <= threshold:
            j += 1

        recorded_cdf = i / len(recorded_sorted)
        simulated_cdf = j / len(simulated_sorted)

        ks_statistic = max(ks_statistic, abs(recorded_cdf - simulated_cdf))

    print(f"\nQueue-time KS statistic: {ks_statistic:.4f}")

    # Wasserstein-1 distance for equally sized empirical samples.
    wasserstein_ms = sum(
        abs(recorded - simulated)
        for recorded, simulated in zip(recorded_sorted, simulated_sorted, strict=True)
    ) / len(recorded_sorted)

    print(f"Queue-time Wasserstein distance (ms): {wasserstein_ms:.2f}")
    print(f"Queue-time Wasserstein distance (hours): {wasserstein_ms / 3_600_000:.2f}")

    # Compare recorded and simulated starts for each tenant.
    print("\nPer-tenant replay fidelity:")
    print(
        "Tenant | Total jobs | Started | Unstarted | "
        "Exact matches | Exact match % | Mean absolute error (hours)"
    )

    tenants = sorted({job["tenant"] for job in workload.values()})

    for tenant in tenants:
        tenant_ids = [job_id for job_id, job in workload.items() if job["tenant"] == tenant]

        tenant_started = [job_id for job_id in tenant_ids if job_id in started]

        tenant_exact = 0
        tenant_errors = []

        for job_id in tenant_started:
            recorded_start = datetime.strptime(
                original[job_id]["start_time"],
                "%Y-%m-%d %H:%M:%S",
            )
            recorded_ms = int((recorded_start - replay_start).total_seconds() * 1000)
            simulated_ms = int(started[job_id]["first_start_ms"])

            error_ms = abs(simulated_ms - recorded_ms)
            tenant_errors.append(error_ms)

            if error_ms == 0:
                tenant_exact += 1

        total = len(tenant_ids)
        count_started = len(tenant_started)
        count_unstarted = total - count_started

        match_pct = 100 * tenant_exact / count_started if count_started else 0.0

        mean_error_hours = (
            sum(tenant_errors) / len(tenant_errors) / 3_600_000 if tenant_errors else 0.0
        )

        print(
            f"{tenant} | {total} | {count_started} | "
            f"{count_unstarted} | {tenant_exact} | "
            f"{match_pct:.2f}% | {mean_error_hours:.2f}"
        )


if __name__ == "__main__":
    main()
