# Trigger menu on measured bursts (2026-12-06)

The README section *Measured bursts (LMTO and Chip A)* explains the results.

| folder | data | what it holds |
|---|---|---|
| `lmto/` | LMTO captures 0-10 of 2026-11-11 (1,226 beam frames) | `summary.md` / `summary.json`: lane sum, noise against Poisson, false alarms on three 2,000,000-frame quiet sequences, injected changes, switch between captures 5-10 and 1-4; `fig_spectrum.png`, `fig_noise.png`, `fig_false_alarms.png`; `plan/` |
| `chip_a/` | Chip A captures 150-160 of 2026-11-12 (1,230 beam frames) | the same, without the switch |
| `replay/lmto/`, `replay/chip_a/` | 2,560 and 1,536 measured frames through `lookback_bench` on laguar (GPU 0, RTX 5060 Ti) | `parity.json` (CUDA recorder against the NumPy reference), `report.json`, `plan.txt` |
| `figs/` | both | explanatory figures from `measured_figs.py`: `fig_what_it_sees.png` (one raw Chip A frame, its spectrum, the watched windows), `fig_trigger_example.png` (a 10 % change at the Chip A edge: statistic, CUSUM, capture), `fig_lmto_examples.png` (a real change between LMTO bursts; a weak change found by the scan); `examples.json` |

Made by `lookback_py/measured_prep.py`, `measured_study.py` and `measured_replay.py`. Prepared data is in `data/measured/`. The replay frame files, captures and dumps on laguar were deleted after the check; `measured_replay.py` regenerates them from `data/measured/*/work`.
