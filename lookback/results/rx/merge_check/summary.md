# Check of the merged tree (laguar, GPU 0, RTX 5060 Ti, 2026-12-06)

Run after `lookback/` moved into this repository (commit 83eab8f), to confirm that the receiver built from the repository behaves as the earlier patched copy did, and that it changes nothing when the recorder is off. Two builds of `stem_daqiri_rx` from the same sources: `-DSTEM_DAQIRI_ENABLE_LOOKBACK=ON` (`build_rx_lookback.sh`) and the default options (OFF).

## Recorder on: the `menu_100g` run repeated

Same config and plan as `../menu_100g/` (100 Gb/s, 30 s, the demonstration menu, `engine: both`), compared with that run's record by `lookback_py/rx_compare.py` (`compare.json`).

| | recorded `menu_100g` | merged build |
|---|---|---|
| frames / buckets / gaps | 47,072 / 2,942 / 0 | 47,072 / 2,942 / 0 |
| fires / triggers / captures | 143 / 51 / 10 | 143 / 51 / 10 |
| captured frames / bytes written | 3,526 / 27,729,592,320 | 3,526 / 27,729,592,320 |
| GPU engine against host engine | 0 mismatches | 0 mismatches |
| decision after handover, p50 | 3.940 ms | 3.943 ms |
| GPU time per bucket, p50 | 2.261 ms | 2.268 ms |

- All 51 triggers, 143 signals and 247 tunings are identical, every field.
- The 10 capture windows are identical; their records differ only in the four wall-clock times.
- The per-frame dumps (`proj.f64`, `extra.f64`, `delta.f64`, `hot.u32`) are identical byte for byte.
- The receiver reported 99.989 Gb/s, 0 incomplete frames, 0 pool drops.
- The captured raw frames could not be compared: the recorded run's captures were no longer on laguar.

This is also the first receiver run of the recorder sources that include the lane-threshold option (`zlp_threshold_adu`, added for the measured bursts); with the option unset the results are unchanged.

## Recorder off

Walking-dot payload at the maximum rate for 15 s (the configuration of `../throughput/max_dot_norec`).

| build | config | result |
|---|---|---|
| default (OFF) | `lookback.enabled: false` (`off_default/`) | 191,776 frames, 814.740 Gb/s, 0 incomplete. Recorded before the merge: 814.571 Gb/s |
| default (OFF) | no `lookback:` block, output validation on (`off_validate/`) | 119,216 frames, 506.434 Gb/s, 0 validation mismatches |
| recorder compiled in (ON) | `lookback.enabled: false`, output validation on (`on_disabled/`) | 119,216 frames, 506.443 Gb/s, 0 validation mismatches |
| default (OFF) | `lookback.enabled: true` (`off_refuses/`) | refuses to start: "lookback.enabled=true needs a stem_daqiri_rx built with -DSTEM_DAQIRI_ENABLE_LOOKBACK=ON" |

- With the recorder off, no recorder output is written (no report, no dump, no captures), with either build.
- Output validation checks every assembled frame against the walking-dot pattern, so it costs throughput; the two validated runs agree to 0.002 %.

Not covered: live network input (synthetic source only), more than one receiver, and the receiver's processing stages.
