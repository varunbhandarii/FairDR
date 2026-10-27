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
operating systems and can be dispatched manually. An explicitly skipped integration
property identifies the missing throughput-greedy adapter until that component merges.

## Single-run execution

Inspect the command with `uv run python scripts/run_single.py --help`. Once the workload
adapter and engine are available, run a materialized scenario from a clean, committed
checkout:

```console
uv run python scripts/run_single.py --config configs/scenarios/venus_top5_2day.yaml --reference --seed 0
uv run python scripts/run_single.py --config configs/scenarios/venus_top5_2day.yaml --events data/interim/events_venus_top5_2day.csv --policy fairdr --seed 0
```

The scenario, seed-free slice and per-seed calibrated calendar come from the workload
component. The supported model requires draining disabled, periodic checkpoint interval
`null`, and zero resume ramp. The driver rejects unsupported options explicitly. It binds
the supplied calendar into the effective configuration and verifies jobs against the
hashed slice before calling the engine at the half-open horizon.

Exports under `data/results/<first-16-run-ID-characters>/` contain a manifest and raw
transition, charge, violation and observation CSVs, with LF endings and integer physical
values. Existing exports are never overwritten. The metrics layer can supply exact
`TenantMetrics` to `fairdr.experiments.output.write_result`; until then, the manifest
marks metrics as `not_computed` and no metrics file or statistical validity claim is made.

## Data

The Helios trace is downloaded, never committed. `scripts/fetch_helios.py` fetches the
archive pinned in `data/README.md`, refuses it unless its size and SHA-256 match, and
extracts it under `data/raw/helios/`. The profile notebook needs the `analysis` group:

```console
uv run python scripts/fetch_helios.py
uv run --group analysis jupyter nbconvert --to notebook --execute notebooks/01_helios_profile.ipynb --output-dir data/interim
```

## Configuration

`configs/base.yaml` is a starter configuration with illustrative two-tenant topology.
Supply real workload data and topology before simulation. It is not a measured Helios run.
YAML loads into frozen Pydantic models; unknown and duplicate keys, fractional integer
quantities, invalid topology, and overlapping event notice intervals are rejected.
`policy.name` selects one of seven policies, and `policy.scoring` holds the scoring
parameters FairDR shares with the greedy-rank baselines as exact decimals.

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
| `configs/scenarios`, `sweeps` | Complete scenario configurations and sweep definitions |
| `data/raw`, `interim`, `results` | Ignored local data; see `data/README.md` |
| `scripts`, `notebooks` | Command entry points and output-free analysis |

Open a feature branch, run checks, and submit a pull request for review. See
[contribution guidance](CONTRIBUTING.md). Public documentation belongs in `docs/`.
