# Local data

`raw/` holds downloaded source archives and extracted traces, `interim/` holds normalized
jobs and calibrated event calendars, and `results/` holds run outputs. Their contents are
ignored by Git.

## Helios trace

- Source: https://github.com/S-Lab-System-Group/HeliosData, licensed CC BY 4.0. Cite the
  Helios paper (Hu et al., SC'21) when using it.
- Pinned archive: `data.zip` at upstream commit `159f0caeec16600b9b6017862952a36aae01c43f`,
  36,437,672 bytes, SHA-256
  `3d22a5f6c0ae669e2fcbfe4200fa9c48664507bc397c677bad8f085222c032ac`.
- Fetch and verify: `uv run python scripts/fetch_helios.py`. The script refuses an archive
  whose size or checksum differs and extracts only paths inside `raw/helios/`.
- Profile: `notebooks/01_helios_profile.ipynb`, run with the `analysis` dependency group.
  It writes its tables to `interim/`.
- Drop and merge lists for Venus come from HeliosArtifact (MIT licence).
- Slices: `uv run python scripts/materialize_helios.py [--full]` writes the slice CSV, a
  `.json` metadata file and a `.scheduler.csv` history file with each job's elapsed time
  at the window start and its user-history runtime estimate (`fairdr.workload.estimates`).
  The slice CSV and its hash do not depend on the history file; rematerialize a slice
  written before the history file existed to give its jobs scheduler estimates.
- Scenarios: `uv run python scripts/generate_scenarios.py` writes `configs/scenarios` and the
  derived full-window slices. The derived slices are the five sample tenants and the window
  without CANCELLED jobs. Each derived slice gets its own `.scheduler.csv`, holding the full
  window's rows for its jobs. The full-window scenarios dispatch by EASY backfill, so their
  runs need these history files, and a missing file is an error. The two-day sample keeps
  FIFO.
- Replay fidelity: `uv run python scripts/replay_fidelity_report.py <run>` compares a run
  with the recorded queue in `raw/helios/data.zip`, using the run's slice in `interim/`.

## Alibaba flexibility statistics

- Source: release v1.1.0 (commit `bc39574d2c3c33d9d356c590a48db2e8dd2f96e1`) of
  https://github.com/meiyilutaustin/asi-trace-power, the artifact of Li, "Beyond Scalar
  Flexibility" (arXiv 2609.05406). Its `pod_hourly_agg.parquet` (50,769,491 bytes, SHA-256
  `46e99955d9c3db8cb2ad5c8ae8296a9fc00932f99a7ef4f5ab72212f966b85f7`) holds sufficient
  statistics of the Alibaba `cluster-trace-gpu-v2026` pod table (Li et al., OSDI '26). Code is
  MIT; derived data is CC BY-NC 4.0 under the trace's research-or-study terms. Cite both papers.
- Fetch and verify: `uv run python scripts/fetch_flexibility.py` writes the table, the server
  inventory aggregate, the power-model configuration and the published results used for
  validation to `raw/alibaba-flexibility/`, each pinned by size and SHA-256.
- Calibrate: `uv run --group analysis python scripts/calibrate_flexibility.py` (pyarrow reads
  the parquet files). It also reads the Helios archive above for the in-domain ceiling.
