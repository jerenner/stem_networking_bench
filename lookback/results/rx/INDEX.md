# Receiver runs (laguar, GPU 0, RTX 5060 Ti, 2026-12-06)

Each folder holds the evaluation (`summary.md`, `summary.json`, figures). Most also have `run/`, with the run's own `config.yaml`, `plan.txt`, `daqiri.log`, `lookback_report.json`, `metadata.txt` and `nvidia_smi.csv`. The README section *Inside the receiver* explains the results.

| folder | run | what it shows |
|---|---|---|
| `mn_100g/` | 100 Gb/s, 30 s, watching Mn L₂,₃ for a 10 % change; four events | detection, onset, captures, latency |
| `two_100g/` | the same stream, watching Mn L₂,₃ and O K | each window fires only on its own events |
| `corr_100g/` | `mn_100g` with the receiver's corrections on | 100 Gb/s still holds; decision latency 7.5 ms |
| `quiet_max/` | 120 s at the maximum rate, no events; replayed at eight budgets | false alarms against the budget |
| `steps_max/` | 300 s at the maximum rate, repeated Mn steps of 5, 7.5, 10 and 20 % | detection delay and onset error against change size |
| `throughput/` | 15 s maximum-rate runs, one component added at a time (logs and reports only) | GPU time per frame of receiver, generator, corrections, recorder |
| `s2_regress/` | step 2 code on the `mn_100g` configuration, `engine: both` (logs and report only) | same triggers as step 1; GPU and host engines agree |
| `menu_100g/` | 100 Gb/s, 30 s, the demonstration menu (6 named statistics, 99-bin scan, coincidence, veto, periodic); five events | each kind of change caught by its own quantity; thickness vetoed; menu cost |
| `menu_quiet_max/` | 300 s at the maximum rate, full menu, no events; replayed at four budgets | false alarms of the menu against the budget |
| `menu_cost/` | menu at the maximum rate (GPU and host engine, and the step 1 plan for comparison); menu at 100 Gb/s with the host engine and with corrections (logs and reports only) | throughput and GPU time of the menu |
| `merge_check/` | after the move into this repository: `menu_100g` repeated with the merged build; default build with the recorder off (reports, configs, `summary.md`) | identical triggers, captures and per-frame values; nothing changes with the recorder off |

The evaluations were made by `lookback_py/rx_evaluate.py`, `rx_calibrate.py` and `rx_delays.py`; those of the menu runs by `rx_menu_eval.py` and `rx_menu_calibrate.py`. Captured raw frames stay on laguar under `/data/lookback_rx/` and are not copied here.

Runs on measured bursts (offline, not in the receiver) are in `results/measured/`; see its `INDEX.md`.
