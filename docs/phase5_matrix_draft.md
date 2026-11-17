# Phase 5 experiment matrix — draft for Vraj review

This is a **planning draft**, not a completed sweep or measured runtime estimate. Confirm the experiment budget and selection with Vraj before executing.

| Study | Workload variant | Seeds | Main axes | Purpose |
|---|---|---|---|---|
| Primary | Full-window all 15 tenants | 0–29 (30) | 7 policies; six-event calibrated calendar | Main fairness / response comparison |
| Error robustness | Full-window all 15 tenants | 0–29 (30) | Error 0/10/25/50/100%; FairDR/Reprieve and throughput-greedy | Sensitivity to runtime predictions |
| Workload concentration | Full-window top five tenants | 0–29 (30) | 7 policies, baseline calendar | Tenant concentration |
| Cancellation ablation | Full-window without cancelled jobs | 0–29 (30) | 7 policies, baseline calendar | Cancellation effect |
| Event stress | Two-day sample for fast screening; full window for confirmed cases | 0–29 (30) | Depth 5/10/15/25/40%; duration 1/2/4/6/10 h; notice 0/10/30/120 min; frequency 2/4/6/10 | Factorial sensitivity; do not blindly run 400 combinations on every policy |

The full factorial contains **400 calendar combinations**, or **84,000 runs** if applied to all seven policies and 30 seeds (before workload variants). That is a sizing bound, **not** the proposed full execution plan. At a measured per-run wall time of `t` seconds and `p` effective parallel workers, the lower-bound compute estimate for `N` runs is `N × t / p` seconds, excluding forks, setup, I/O and contention. Fill in `t` from the team's measured clean-checkout full-window reference; no measured value is available in this ZIP.

Dependencies: approved 15-tenant/135-node quota table; finished D28 distribution specification and pinned vectors; clean-checkout reference and calibrated targets; Vraj's forked attribution/sweep runner; Anuj's performance work. Select a screening design and final run budget with Vraj rather than treating every factorial cell as mandatory.
