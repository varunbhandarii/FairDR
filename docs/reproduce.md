# Reproducing the study

Every command runs from the repository root of a clean checkout at tag `v1.0` (or at
`study-runs`, `63816c2`, for the runs themselves; no simulation file differs between them).
`N` is the worker count. Paths such as `refs/`, `runs/` and `analysis/` are any local
folders; the study used `/mydata/p5/...` on its compute nodes.

## Setup and inputs

```console
uv python install
uv sync --locked
uv run python scripts/fetch_helios.py          # Helios archive, size and SHA-256 checked
uv run python scripts/materialize_helios.py    # slices, sidecars and scheduler histories
uv run python scripts/fetch_flexibility.py     # Alibaba flexibility statistics (event depth context)
uv run --group analysis python scripts/calibrate_flexibility.py --out data/results/flexibility-calibration
```

The `study-results` release holds:

| Asset | Contents |
| --- | --- |
| `tables.tar.gz` | `tables/<analysis>/runs.csv` for every analysis folder (and `tenants.csv` for block A and B); `sources.csv` with each table's SHA-256 |
| `summaries.tar.gz` | each analysis folder's `summary.md` (every within-folder table the report quotes); block H's `seeds.csv`; block I's per-instance JSON. The exact-fraction `summary.json` and `paired.csv` (about 4 GB) are not released; `summarize_headline_tables.py` rewrites them from a folder's tables and its runs' manifests |
| `events.tar.gz` | every calibrated calendar (`events/<cell>.csv`) |
| `secondary.tar.gz` | `pairs.csv`, `trends.csv`, `means.csv`, `tables.md`, `cells.md`; fallback shares; validation-suite JSON |
| `lambda-study.tar.gz` | the λ study: `tables/L-<lambda>/` (`runs.csv`, `tenants.csv`) and `summaries/L-<lambda>/summary.md` for λ = 0, 10⁻⁸, 10⁻⁷ and 3×10⁻⁷; `selection.txt`; the λ = 0 mechanism decomposition (`tables/mechanism-lambda0/`, `summaries/mechanism-lambda0/`). It unpacks next to `tables.tar.gz` and `summaries.tar.gz` |

## Runs

1. **References.** One zero-event reference per seed for every calendar's base configuration:
   `uv run python scripts/run_sweep.py configs/sweeps/R/<base>/<base>.sNNN-NNN.yaml --reference --workers N --output-root refs/<base>`.
   `anchor` serves the anchor and every block C cell; block E and F cells and FIFO (G5)
   have their own; `anchor-unshaken` serves G2.
2. **Calendars.** `uv run python scripts/calibrate_events.py --config configs/study/ref-<base>.yaml --references refs/<base> --first-seed 20 --seeds 40 --output events/<cell>.csv`,
   adding the cell's factor: `--depth-percent 5|10|15|40`, `--duration-hours 1|2|6|10`,
   `--notice-minutes 0|10|120`, `--frequency 2|4|10`, `--duration-hours H --depth-percent D`
   for duration-scaled depth (2 h 23.8, 4 h 21.2, 6 h 20.0, 10 h 18.8) and
   `--cluster-starts` for trace position (pos09 2020-09-09 2020-09-16, pos10 2020-09-10
   2020-09-17, pos11 2020-09-11 2020-09-18). The anchor calendar covers seeds 0 to 79.
3. **Sweeps.** `uv run python scripts/run_sweep.py configs/sweeps/<block>/<cell>/<file>.yaml --events events/<cell>.csv --attribution --placebos 0 --shakes 0 --dose-placebos 0 --workers N --output-root runs/<block>/<cell>`.

| Block | Sweep files | Calendar | Attribution flags |
| --- | --- | --- | --- |
| A (primary, seeds 20 to 79) | `A/anchor/*` | `anchor` | `--shakes 19` (seeds 20 to 39 also `--placebos 19 --dose-placebos 19`) |
| A2, G1, G3 | `A2/anchor`, `G1/anchor`, `G3/anchor` | `anchor` | counterfactual-only |
| B (seeds 0 to 19) | `B/anchor/*` | `anchor` | counterfactual-only |
| C (21 cells) | `C/<cell>/arms.s020-059.yaml` | `<cell>` | counterfactual-only |
| D and D-abl | `D/<level>`, `D-abl/<level>` | `anchor` | counterfactual-only |
| E (10 cells) and λ = 0 | `E/<cell>`, `E/anchor-lambda0` | `<cell>`, `anchor` | counterfactual-only |
| F | `F/top5`, `F/nocancel` | `top5`, `nocancel` | counterfactual-only |
| G2 | `G2/anchor` | `anchor-unshaken` | counterfactual-only |
| G5 | `G5/anchor` | `fifo` | counterfactual-only |
| G6 | `G6/anchor/*` | `anchor` | `--shakes 19 --shake-kind jitter` |
| λ study (exploratory) | `L/<lambda>/arms.s000-019.yaml` (a test of the chosen setting on seeds 20 to 59 runs only when the rule moves off η = 1, λ = 10⁻⁶) | `anchor` | counterfactual-only |

A sweep resumes where it stopped: stored runs with the same identity are skipped. Running a
sweep in parts with its seed list restricted gives the same runs under other identities
(the identity includes the sweep file's hash); `scripts/check_digests.py` confirms the final
states agree.

## Analyses

4. **Per-run tables and summary** for each analysis folder (a folder of the run folders to
   analyse together):
   `uv run python scripts/analyze_gated_headline.py <family> --references refs/<base> --data-root . --out analysis/<name> --baseline "fairdr eta=1" --gate none --workers N`.
   Block A's primary analysis uses `--gate shaken`; the τ sensitivities add
   `--tau-ms 5000|60000|600000`; the 1 s floor and dose diagnostics use `--gate floor` and
   `--gate dose`. If the analyzer's own summary step is slow, stop it after `tests.csv` and run
   `uv run python scripts/summarize_headline_tables.py analysis/<name> --runs <family> --references refs/<base> --baseline "fairdr eta=1"`;
   the outputs are byte-identical.
5. **Parts.** `uv run python scripts/merge_part_tables.py analysis/<name> analysis/<part1> analysis/<part2> ...`,
   then the summary command above on the merged folder.
6. **Cross-folder comparisons.** `uv run python scripts/gather_analysis_tables.py tables analysis/*`,
   then `uv run python scripts/secondary_comparisons.py tables out --workers N` and
   `uv run python scripts/render_result_tables.py out`.

## Where each result comes from

| Result | Source | Command |
| --- | --- | --- |
| Primary comparisons P1 to P3, secondary metrics of the primary arms | `analysis/A-primary/summary.md` | step 4 with `--gate shaken` |
| Sensitivities (ungated, blocked backfill, unshaken trace, 12 h window, τ) | `A-ungated`, `G1`, `G2-anchor`, `G3`, `A-tau5s`, `A-tau60s`, `A-tau600s` summaries; figure `primary_sensitivity` | step 4; `make_result_figures.py` |
| FIFO dispatch (G5), jittered gate (G6) | `G5-anchor`, `G6` summaries | step 4 |
| η frontier, queue-aware arm | `B`, `B-queue-aware` summaries; `pairs.csv` family `B.queue-aware`; figure `harm_waste_selection` | step 4, 6 |
| Agreement with least-debt-first | `B-lex/summary.md` | `uv run python scripts/analyze_large_eta.py --config configs/study/ref-anchor.yaml --events events/anchor.csv --seeds 0 ... 19 --etas 0 1 2 4 8 16 64 256 1024 --placebos 0 --workers N --out analysis/B-lex` |
| Other arms on the anchor | `pairs.csv` family `A2` | step 6 |
| Calendar cells and trends | `pairs.csv` families `C.*`, `trends.csv` sets `C.*`, `cells.md`, figure `cells_p1` | step 6 |
| Prediction error and the planner | `pairs.csv` families `D.*`, `trends.csv` sets `D.C3.*` | step 6 |
| Prediction accuracy per run | each manifest's `predictions` (`relative_rmse`, `within_100_percent`) | `scripts/report_prediction_accuracy.py --seed S` recomputes it |
| Share of callbacks in fallback | `fallback/fallback-<level>.csv` | `uv run python -m scripts.fallback_share configs/sweeps/D/<level>/arms.s020-059.yaml events/anchor.csv runs/D/<level> fallback-<level>.csv --workers N` |
| Model cells, checkpoint-cost ablation | `pairs.csv` families `E.*`, `cells.md` | step 6 |
| Workload variants | `pairs.csv` family `F.P` | step 6 |
| Offline references R1 and R2 | `I-reserved/`, `I-blocked/` | `uv run python scripts/offline_reference.py --root . --sweep configs/study/offline/sample-sweep-reserved.json --calendar events/sample.csv --dispatch easy --workers N --output analysis/I-reserved` (and `blocked`), then `uv run python scripts/offline_reference_table.py analysis/I-reserved analysis/I-blocked` |
| Feasibility under both backfill settings | `H-*/summary.md` | the two-day sample's references and runs (`configs/study/sample-*.yaml`), then `scripts/analyze_burden_spread.py` |
| Mechanism (harm by kind) | `mechanism/summary.md` | `uv run python scripts/diagnose_mechanism.py --config configs/study/run-anchor-eta.yaml --events events/anchor.csv --seeds 20 21 22 23 24 --policies fairdr throughput-greedy per-event-proportional hypp-cumulative-watts least-debt-first water-filling --placebos 19 --workers N --out analysis/mechanism` |
| Validation suite, arrival feedback, ranking sensitivities | `validation-fifo.json`, `validation-easy-reserved.json` | `uv run python -m scripts.validation_report --dispatch fifo --seeds 5 --workers N --out out/vr-fifo`; `--dispatch easy --deferred-backfill reserved` |
| Harm against waste | figures `harm_waste_anchor` and `harm_waste_selection` | `make_result_figures.py` |
| λ study (exploratory) | `L-*` tables and summaries, `selection.txt`; figure `harm_waste_selection` | step 4 per λ folder with `--gate none`, then `uv run python scripts/select_lambda.py 0=tables/L-lam0/runs.csv 0.00000001=tables/L-lam1e-8/runs.csv 0.0000001=tables/L-lam1e-7/runs.csv 0.0000003=tables/L-lam3e-7/runs.csv 0.000001=tables/B/runs.csv`. The rule kept η = 1, λ = 10⁻⁶ (exit status 3), so no held-out test ran and `pairs.csv` has no `L.*` family |
| Mechanism at λ = 0 (exploratory) | `mechanism-lambda0/summary.md` | `uv run python scripts/diagnose_mechanism.py --config configs/study/run-anchor-lam0.yaml --events events/anchor.csv --seeds 20 21 22 23 24 --policies fairdr --placebos 19 --workers N --out analysis/mechanism-lambda0` |
| Cross-machine determinism | final digests of the same configurations | `uv run python scripts/check_digests.py "<archives of one machine>" "<archives of the other>"` |
