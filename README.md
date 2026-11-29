# Reprieve (FairDR)

Reprieve is a debt-weighted pause policy for multi-tenant GPU clusters that must curtail
power during repeated grid demand-response events. This repository holds the deterministic
trace-driven simulator, the seventeen policies it compares, the event-forked attribution of
curtailment-caused slowdown, and every script that produced the study's results. The Python
package is `fairdr`, and configurations name the Reprieve policy `fairdr`.

The study replays the Helios Venus trace (1 to 26 September 2020, 15 tenants, 23,997 jobs)
under curtailment calendars calibrated per seed. It asks how each policy distributes
curtailment-attributed slowdown across tenants over many events, what that costs in wasted
GPU-hours, and how the answer moves with the event regime, runtime-prediction error and the
cost of pausing.

## 1. Repository and frozen versions

| Item | Value |
| --- | --- |
| Repository | `github.com/varunbhandarii/FairDR`, branch `main` |
| Simulation commit | `63816c2` (tag `study-runs`): every reported run executed at this commit |
| Analysis commit | `5ac3806` (tag `study-analysis`): per-run tables, summaries and comparisons |
| Submission version | tag `v1.0`: this README, the reproduction scripts and the sweep files |
| Results data | GitHub release `study-results`: per-run analysis tables, summaries, calendars, comparison outputs and the exploratory λ study |

A run's identity is the SHA-256 of its canonical configuration, the full git commit, the
lockfile digest and the materialized input table. Its manifest records each component and
the simulator's final state digest. The sweep runner refuses a checkout with uncommitted
changes and refuses to reuse a stored run whose identity differs. Between `63816c2` and
`5ac3806` only analysis, reporting and validation code changed; no file a simulation run
executes differs, so the runs reproduce from either commit or from `v1.0`.

## 2. Architecture and execution path

```
Helios trace ─> slice, warm start ─> workload adapter ─> engine ─────────────> run export
(fetch_helios)  (materialize_helios)  (job specs, keyed    (heap event loop,      (manifest, charges,
                                       attributes, shake)   policy callbacks)      transitions, observations)
calendar per seed (calibrate_events) ──────────────────────────┘
        │
        ▼
event-forked attribution: at each notice the run forks into a branch without that event;
a job's delay is the difference against that branch, split into direct ledger time,
residual and indirect harm, which enters only when a shaken-pair test gates it in
        │
        ▼
per-run tables (analyze_gated_headline) ─> summary (summarize_headline_tables)
 ─> merged parts (merge_part_tables) ─> cross-folder comparisons and trends
 (secondary_comparisons) ─> tables and figures (render_result_tables, make_result_figures)
```

| Module | Role |
| --- | --- |
| `fairdr.config` | Frozen Pydantic run and sweep configuration with strict units; a sweep is a base run, explicit seeds and a grid of scalar axes |
| `fairdr.rng` | Identity-keyed randomness: every draw is a pure function of (root seed, stream, entity, index) |
| `fairdr.workload` | Helios slicing (`helios`), job specs (`adapter`), seeded arrival shaking (`shake`), scheduler runtime estimates (`estimates`), calendars and their calibration (`events`) |
| `fairdr.core.engine` | Deterministic heap-based discrete-event simulator: a GPU partition per tenant under a shared facility power cap, EASY backfill, pause, checkpoint, restore and rollback, node draining, snapshot and fork |
| `fairdr.policies` | The policy protocol and seventeen policies: Reprieve (`fairdr`); the core baselines throughput-greedy, per-event proportional and HyPP-style; nine other arms; the horizon planner; two reference selectors |
| `fairdr.experiments` | Run identity, single runs, resumable parallel sweeps (`sweep`), forked attribution (`attribution`), headline metrics (`headline`), atomic export (`output`) |
| `fairdr.metrics` | Exact per-run metrics as fractions: attributed slowdown, the shaken-pair gate, the fair-share reference, paired inference (permutation test, Holm, t, BCa and bootstrap-t intervals, Wilcoxon, Page's L) |
| `fairdr.offline` | Offline references: exact search over pause sets (R1) and a CP-SAT lower bound (R2) |
| `fairdr.flexibility` | Event depth and duration positioned against published Alibaba GPU-cluster flexibility statistics |

**One run.** `load_config` validates the configuration. `experiments.inputs` builds the
engine inputs: jobs from the slice with keyed power and prediction attributes, the shaken
arrivals and the calendar. `experiments.identity` fixes the run ID. `engine.create_sim` and
`engine.run_until` run the event loop, calling the policy at each event notice, start and
end and at every dispatch decision under a cap, and `experiments.output` exports the run
atomically. With `--attribution`, `experiments.attribution` forks the run at each notice and
records each branch's observations, and `metrics.forked` turns them into per-job attributed
delay and per-tenant slowdown `x_u`. M1 is the largest `x_u` (the worst tenant), M2 the mean
`x_u` and M6 the wasted GPU-hours.

**One sweep.** `scripts/run_sweep.py` expands a sweep file into planned runs in run-identity
order, skips runs already stored with the same identity and attribution settings, runs the
rest on a process pool and writes an index of every run's identity and final digest.

## 3. Environment and dependencies

- **Toolchain.** [uv](https://docs.astral.sh/uv/) and Git. `.python-version` pins CPython
  3.13.9 and `uv.lock` pins every dependency: NumPy, Pydantic, PyYAML and OR-Tools, with
  matplotlib and pandas in the `analysis` group.
- **Platforms.** Windows 11 and Ubuntu 22.04. The study ran on CloudLab nodes (Emulab d430,
  d710 and d820; Utah d6515; Clemson c6320, c6420 and r6615; Wisconsin c220g5). Outputs are
  byte-identical across platforms except asymptotic Wilcoxon p-values, which can differ in
  their last digits on Windows (platform `erfc`); the reported summaries were written on Linux.
- **Resources.** No GPU is needed. A counterfactual-only full-window run takes about 10 to
  15 minutes and 1.5 GB of memory on one core (2.6 GB with 10-minute checkpoints); a run with
  19 shaken pairs per event takes about 4 hours. A run folder holds about 240 MB, mostly
  `transitions.csv`, which can be deleted once the run is analysed.
- **Data.** The Helios trace (CC-BY-4.0) is downloaded and checked by SHA-256, never
  committed; see `data/README.md`.

```console
uv python install
uv sync --locked
uv run python scripts/fetch_helios.py
uv run python scripts/materialize_helios.py
```

## 4. Reproduction procedure

[`docs/reproduce.md`](docs/reproduce.md) gives the command for every figure and table. In
short:

**From the released tables (minutes).** Download the `study-results` release and extract
`tables.tar.gz` and `lambda-study.tar.gz` into one folder (both fill `tables/`), then:

```console
uv run python scripts/secondary_comparisons.py tables out --workers 8
uv run python scripts/render_result_tables.py out
uv run --group analysis python scripts/make_result_figures.py tables out/pairs.csv --out figures
```

These rewrite `pairs.csv`, `trends.csv` and `means.csv` (every cross-folder comparison,
trend and mean), the Markdown tables and the three result figures. Each analysis folder's own
summary (`summary.md`: paired tables for M1 to M6, Jain and the fair-share reference) is in
the release beside its tables.

**From the runs (node-days).** Every sweep file the study ran is in `configs/sweeps/`,
named `<block>/<cell>/<arms>.s<first>-<last>.yaml` for its seed range, with checksums in
`configs/SHA256SUMS`; reference and calibration configurations are in `configs/study/`.
Runs that were split across machines used the same files with the seed list restricted.

1. Zero-event references, one per seed:
   `uv run python scripts/run_sweep.py configs/sweeps/R/anchor/anchor.s000-009.yaml --reference --workers N --output-root refs/anchor`
2. Calendars calibrated per seed on the references (released under `events/`):
   `uv run python scripts/calibrate_events.py --config configs/study/ref-anchor.yaml --references refs/anchor --first-seed 0 --seeds 80 --output events/anchor.csv`.
   Cells add `--depth-percent`, `--duration-hours`, `--notice-minutes`, `--frequency` or
   `--cluster-starts`.
3. Runs:
   `uv run python scripts/run_sweep.py SWEEP --events events/CELL.csv --attribution --placebos 0 --shakes 0 --dose-placebos 0 --workers N --output-root runs/NAME`.
   Block A's primary runs use `--shakes 19`, and G6 adds `--shake-kind jitter`.
4. Per-run tables and summary of each analysis folder:
   `uv run python scripts/analyze_gated_headline.py FAMILY --references refs/CELL --data-root . --out analysis/NAME --baseline "fairdr eta=1" --gate none`,
   with `--gate shaken` for block A's primary analysis and `--tau-ms` for the τ
   sensitivities. Parts of one family analysed separately merge exactly with
   `scripts/merge_part_tables.py` followed by `scripts/summarize_headline_tables.py`.
5. Collect the tables with `scripts/gather_analysis_tables.py tables analysis/*` and continue
   as above.

**Other analyses.** `scripts/offline_reference.py` (R1 and R2);
`python -m scripts.validation_report` (statistical validation, arrival feedback and ranking
sensitivities); `scripts/diagnose_mechanism.py` (harm by kind); `python -m scripts.fallback_share`
(share of callbacks in prediction-free fallback, replayed and digest-checked);
`scripts/analyze_large_eta.py` (agreement with least-debt-first); `scripts/select_lambda.py`
(the exploratory λ study's selection rule); `scripts/check_digests.py` (final digests of the
same configurations across machines).

## 5. Verification and ownership

**Checks run on every change.**

```console
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -n auto
```

The suite has 2,102 tests: unit tests, Hypothesis properties (`HYPOTHESIS_PROFILE=randomized`
explores 1,000 examples per property), stateful tests of the engine, golden runs, and the
exact validation identities in `tests/validation` (attribution identities, integer scaling
and relabeling invariances, Little's law, quota and idle-floor checks, rollback
monotonicity, hold linearity) with an independent zero-event dispatcher. CI
(`.github/workflows`) runs the same checks on Ubuntu and Windows.

**Evidence that the results are what the code computes.**

- The independent dispatcher reproduces the engine's zero-event starts and finishes on the
  two-day sample and on the full window (23,997 jobs) with no mismatch, under FIFO and under
  EASY backfill.
- Throughput-greedy returns exactly Reprieve's actions at η = 0 (property tests in
  `tests/property`), and the FIFO arm reproduces the published HeliosArtifact FIFO starts
  once their tie order is matched.
- The same configurations swept on an AMD EPYC node and on two Intel Xeon node types reached
  identical final digests (160 of 160), and 240 replays of block D's Reprieve runs matched
  their stored identities and final digests.
- Merged parts equal one analysis of all the runs (checked byte for byte on a split family),
  and `secondary_comparisons.py` reproduces the archived comparisons from the released tables.

**Ownership.**

| Component | Owner |
| --- | --- |
| Baseline policies (`policies/baselines.py`, `common.py`) and their reproduction | Kailash Anand |
| Reprieve policy (`policies/fairdr.py`, `limits.py`, `admission.py`), η and ablations | Varun Bhandari |
| Data and workload (`workload/`, `materialize_helios.py`, `calibrate_events.py`) | Abinanth Chandrasekaran |
| Simulator and models (`core/`, `model/`, power and checkpoint model) | Anuj Dakhara |
| Evaluation and validation (`experiments/attribution.py`, `metrics/`, `tests/validation`) | Vraj Patel |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and review rules. The code is under
the [MIT license](LICENSE); the Helios trace and the flexibility statistics keep their own
licenses (`data/README.md`).
