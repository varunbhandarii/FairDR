# FairDR

FairDR is a Python library for deterministic GPU demand-response scheduling experiments.
The repository supplies validated configuration, keyed randomness, shared greedy
selection, FairDR's quota-capped direct-debt ledger, and a single-run driver. The event
engine, baseline adapters, workload adapter and metrics still require their component
implementations before the driver can produce simulation results.

## Development

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then run
these commands from the repository root on Windows, Linux, or macOS:

```console
uv python install
uv sync --locked
uv run pre-commit install
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -n auto
uv build
```

`.python-version` pins CPython 3.13.9. `uv.lock` pins dependencies. CI runs the same
checks on Ubuntu and Windows with the deterministic Hypothesis profile. Use
`uv lock --upgrade` deliberately when updating dependencies and review the lockfile.
Pre-commit checks lint/format, lock consistency, and strips notebook outputs.

The `randomized` Hypothesis profile explores 1,000 examples per property without
derandomization. Run it locally by setting `HYPOTHESIS_PROFILE=randomized`, then running
`uv run pytest tests/property`. The Randomized properties workflow also runs on both
operating systems and can be dispatched manually.

## Running the burden-spread study

From a clean, committed checkout with the Helios archive fetched:

```console
uv run python scripts/materialize_helios.py
for seed in $(seq 0 29); do uv run python scripts/run_single.py --config configs/scenarios/venus_top5_2day.yaml --reference --policy throughput-greedy --seed $seed; done
uv run python scripts/calibrate_venus.py
for seed in $(seq 0 29); do for policy in throughput-greedy fairdr; do uv run python scripts/run_single.py --config configs/scenarios/venus_top5_2day.yaml --events data/interim/events_venus_top5_2day.csv --policy $policy --seed $seed; done; done
uv run python scripts/analyze_burden_spread.py data/results --slice data/interim/venus_top5_20200921.csv --identity passed --out data/interim/burden-analysis
uv run --group analysis python scripts/make_figures.py data/interim/burden-analysis --out data/interim/burden-figures
```

The materializer writes the seed-free slice and its sidecar, and checks the recorded counts.
Each reference run is the scenario with an empty calendar; calibration reads one reference
per seed from `data/results` and writes each event's target as 75 percent of the reference
draw just before the event starts. The analysis reads every run under `data/results`, which
must hold run folders only, and needs `--identity` to state the outcome of
`tests/property/test_identity_runs.py` at the analysed commit. `uv run python
scripts/replay_fidelity_report.py data/results/<reference run>` compares a zero-event
replay with the recorded trace, per tenant and pooled, on the whole window and on submissions
from 11 to 22 September. It leads with the Wasserstein distance of queue times and the
zero-wait shares, then gives quantile and mean JCT errors, the exact-start share, the KS
distance with a sensitivity that counts waits under 60 s as zero, and hourly utilization
against the same jobs' recorded busy GPUs. It reads the run's own slice unless `--slice`
names another; with `--against <run>` it compares two runs, such as for an input-shaking
noise floor.

The supported model requires draining disabled, periodic checkpoint interval `null` and zero
resume ramp; the driver rejects other options. It binds the supplied calendar into the
effective configuration and verifies jobs against the hashed slice. Exports under
`data/results/<first-16-run-ID-characters>/` contain a manifest and raw transition, charge,
violation and observation CSVs with LF endings and integer physical values; existing exports
are never overwritten.

## Data

The Helios trace is downloaded, never committed. `scripts/fetch_helios.py` fetches the
archive pinned in `data/README.md`, refuses it unless its size and SHA-256 match, and
extracts it under `data/raw/helios/`. The profile notebook needs the `analysis` group:

```console
uv run python scripts/fetch_helios.py
uv run --group analysis jupyter nbconvert --to notebook --execute notebooks/01_helios_profile.ipynb --output-dir data/interim
```

Event depth and duration are positioned against the Alibaba 2026 GPU trace through the
sufficient statistics published with Beyond Scalar Flexibility, also pinned in
`data/README.md`. The calibration recomputes the paper's figures as a check, then reports
dependable relief and feasible depth by duration under that paper's power model and ours:

```console
uv run python scripts/fetch_flexibility.py
uv run --group analysis python scripts/calibrate_flexibility.py --out data/results/flexibility-calibration
```

## Validation

`tests/validation` holds the exact validation tests: attribution identities, integer
scaling and relabeling invariances, Little's law, quota and idle-floor checks, rollback
monotonicity and hold linearity. They run with the rest of the suite. The statistical
validation (independent dispatcher on the sample and the full window, common random
numbers, every policy against the random-victim floor, input shaking, arrival feedback,
sensitivity rankings and hold anomalies) reads the sample matrix and its calendars from
`data/interim` and writes JSON:

```console
uv run python -m scripts.validation_report --seeds 5 --workers 4 --out data/results/validation
```

`--dispatch easy` runs every section with EASY backfill and user-history scheduler
estimates; the slices then need their `.scheduler.csv` history files, written by
`scripts/materialize_helios.py`. `--deferred-backfill reserved` (with `--dispatch easy`)
sets `engine.deferred_backfill: reserved` in every configuration the report builds; the
default is `blocked`. The exact tests and the report cover every policy `build_policy`
constructs, and the exact tests run under both dispatchers.

## Configuration

`configs/base.yaml` is a starter configuration with illustrative two-tenant topology.
Supply real workload data and topology before simulation. It is not a measured Helios run.
YAML loads into frozen Pydantic models; unknown and duplicate keys, fractional integer
quantities, invalid topology, and overlapping event notice intervals are rejected.
`policy.name` selects one of seventeen policies: `fairdr` (with `policy.admission_aware` for
its admission-aware variant); the baselines `throughput-greedy`, `per-event-proportional`,
`hypp-cumulative-watts`, `astraea-style`, `fixed-priority`, `round-robin-burden`,
`equal-cap`, `random-victim` and `themis-style`; HyPP-style's memory horizons
`hypp-no-memory`, `hypp-daily-reset` and `hypp-decayed`; the horizon planner's two arms,
`horizon-planner` and `horizon-planner-no-forecast`; and two reference policies on FairDR's
ledger, `least-debt-first` (FairDR's large-eta limit) and `water-filling` (its
debt-updating ablation). `policy.scoring` holds the scoring parameters FairDR shares with
the greedy-rank baselines and the reference policies as exact decimals.

```python
import hashlib
from pathlib import Path
from fairdr.config import load_config
from fairdr.experiments.identity import make_run_identity

config = load_config(Path("configs/base.yaml"))
# Supply the full commit of a clean, committed checkout (git rev-parse HEAD).
identity = make_run_identity(
    config,
    git_commit="0123456789abcdef0123456789abcdef01234567",
    lockfile=Path("uv.lock").read_bytes(),
    inputs_sha256=hashlib.sha256(Path("data/interim/jobs.csv").read_bytes()).hexdigest(),
)
```

Run IDs are SHA-256 hashes of versioned canonical configuration, full git commit,
the exact lockfile digest and the materialized input table. YAML key order, omitted
default fields and the listing order of tenants or events do not change identity. The manifest also records each component digest. Uncommitted source
edits are not represented by a git commit: commit changes before producing results.

## Layout

| Path | Purpose |
| --- | --- |
| `src/fairdr/core`, `model` | Engine contracts, immutable inputs, and log records |
| `src/fairdr/policies` | Policy protocol, actions, and serializable state |
| `src/fairdr/workload` | Workload adapter contract |
| `src/fairdr/experiments`, `metrics`, `rng.py` | Identity and typed extension points |
| `tests/unit`, `property`, `stateful`, `golden` | Tests and future independently verified oracles |
| `tests/validation` | Exact validation identities and an independent zero-event dispatcher |
| `configs/scenarios`, `sweeps` | Complete scenario configurations and sweep definitions |
| `data/raw`, `interim`, `results` | Ignored local data; see `data/README.md` |
| `scripts`, `notebooks` | Command entry points and output-free analysis |

Open a feature branch, run checks, and submit a pull request for review. See
[contribution guidance](CONTRIBUTING.md). Public documentation belongs in `docs/`.
