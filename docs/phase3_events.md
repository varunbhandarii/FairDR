# Phase 3 calendar specification — implementation status

The event calendar generator is in `fairdr.workload.phase3_calendar`; the reference-based target calibration CLI is `scripts/calibrate_phase3.py`. Calendar times are integer milliseconds, intervals are notice-to-end nonoverlapping, and event ends must precede the horizon.

| Dimension | Implemented sweep values | Basis in Phase 3 assignment §3.2 |
|---|---|---|
| Depth (% reference facility draw) | 5, 10, 15, 25, 40 | PG&E/SCE minimum 15%; EPRI Phoenix 25% of **IT** load (not facility); London up to 40%. The 5% and 10% sweep values are experimental choices, not directly prescribed by a cited trial. |
| Duration (hours) | 1, 2, 4, 6, 10 | London up to 10 h; PG&E/SCE up to 6 h; PJM 4–10 h; Phoenix 3 h. The exact grid is a modeling choice. |
| Notice (minutes) | 0, 10, 30, 120 | London real-time; ERCOT ERS-10/30; PJM 30-min default and 120-min exception. |
| Frequency (event days) | 2, 4, 6, 10 | PJM six days; PG&E/SCE up to ten events/month; two/four are sensitivity settings. |

The default 26-day schedule uses six weekday events in two three-day clusters, 15:00 local start, four-hour duration, and 30-minute notice. **Cluster spacing, 15:00 start and the six-event default are provisional implementation choices pending team ratification**; the Phase 3 document's cited programs do not uniquely determine a 26-day weekday calendar. Depth is converted to an absolute facility-power cap using each seed's zero-event reference power at event start; it is not a direct percent-of-GPU-only cap.

To calibrate, first create compatible clean-checkout full-window zero-event reference runs for seeds 0–29, then run `scripts/calibrate_phase3.py --config <approved-full-window.yaml> --references <reference-directory>`. The reference checker rejects mismatched horizon, workload and run configuration. **No calibration result is claimed until those runs exist.**
