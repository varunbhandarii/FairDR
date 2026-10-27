"""Run a materialized workload with a fixed calendar and export auditable raw records."""

import argparse
import csv
from importlib import import_module
from pathlib import Path
from typing import get_args

from fairdr.config import PolicyName, RunConfig, load_config
from fairdr.experiments.output import write_result
from fairdr.experiments.single import run
from fairdr.model.inputs import CurtailmentEvent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--events", type=Path, help="Calibrated event CSV, filtered to the selected seed"
    )
    parser.add_argument("--reference", action="store_true", help="Use an empty event calendar")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--policy", choices=get_args(PolicyName.__value__))
    parser.add_argument("--output-root", type=Path, default=Path("data/results"))
    args = parser.parse_args()
    if args.reference and args.events:
        parser.error("Choose --reference or --events, not both")
    try:
        config = load_config(args.config)
        raw = config.model_dump()
        if args.seed is not None:
            raw["root_seed"] = args.seed
        if args.policy is not None:
            raw["policy"]["name"] = args.policy
        config = RunConfig.model_validate(raw)
        events = tuple(CurtailmentEvent(**event.model_dump()) for event in config.events)
        if args.reference:
            events = ()
        elif args.events:
            with args.events.open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                required = {"seed", "event_id", "notice_ms", "start_ms", "end_ms", "target_w"}
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise ValueError("Calibrated event CSV is missing required columns")
                events = tuple(
                    CurtailmentEvent(
                        *(
                            int(row[field])
                            for field in ("event_id", "notice_ms", "start_ms", "end_ms", "target_w")
                        )
                    )
                    for row in reader
                    if int(row["seed"]) == config.root_seed
                )
                if not events:
                    raise ValueError("No calibrated events found for the selected seed")
        try:
            adapter_module = import_module("fairdr.workload.adapter")
        except ModuleNotFoundError as error:
            if error.name != "fairdr.workload.adapter":
                raise
            raise NotImplementedError(
                "The workload owner's HeliosSliceAdapter has not been supplied"
            ) from error
        quotas = {
    tenant.tenant: tenant.quota_gpus
    for tenant in config.topology.tenants
        }

        jobs = adapter_module.HeliosSliceAdapter(quotas).load(
    Path(config.workload_path),
    root_seed=config.root_seed,
        )
        result = run(config, jobs, events)
        print(write_result(result, args.output_root))
    except (ValueError, OSError, NotImplementedError) as error:
        parser.exit(2, f"Run unavailable: {error}\n")


if __name__ == "__main__":
    main()
