# Triggered look-back recorder for the DoEELS receiver

A GPU recorder for the DoEELS receiver (`cpp_daqiri/` in this repository). It is optional and off by default: the receiver is built without it unless CMake gets `-DSTEM_DAQIRI_ENABLE_LOOKBACK=ON`, and it does nothing unless the receiver's YAML has `lookback.enabled: true`. It works in three steps:

1. Keep the most recent raw frames in a ring buffer in GPU memory.
2. Reduce every frame to a spectrum and a few window sums as it arrives.
3. Run a change detector on those sums.

When something changes in the specimen or the instrument, the recorder saves the raw frames from before the change (the look-back) to some time after it, and lets the rest of the stream go. Spectra and window sums are kept for every frame.

It was built in three stages, and then run on measured frames:

1. **Offline** (most of this document):
   - simulated 256 × 3840 fast-ROI frames of an LMTO particle with five scripted events;
   - a NumPy reference;
   - a CUDA/C++ recorder that does the same arithmetic;
   - a replay benchmark that feeds buckets at a set rate, the way the DAQIRI receiver hands them over.
2. **Inside the receiver** (*Inside the receiver*). The same recorder runs in `stem_daqiri_rx`, fed by its synthetic source: simulated full 1024 × 3840 spectra are pushed through the real receive path at 100 Gb/s and above, on one RTX 5060 Ti. The trigger there watches chosen windows of the spectrum for a set relative change.
3. **Trigger menu** (*Trigger menu (step 2)*). More kinds of quantity (ratios, edge position, matched templates, a scan of the whole core-loss range), more rules (level, drift) and logic between them (coincidence, veto, periodic), with the trigger arithmetic moved into GPU kernels. It runs in the receiver at 100 Gb/s on the same RTX 5060 Ti.
4. **Measured bursts** (*Measured bursts (LMTO and Chip A)*). The menu run over the measured DoEELS bursts of LMTO and Chip A, to see what real detector noise does to false alarms and delays, and measured frames replayed through the CUDA recorder.

## Results at a glance

**Measured bursts** (LMTO captures 0–10, Chip A captures 150–160; 123 frames per burst, top detector half):

- **The trigger works on real frames once four things are in place.** Three corrections before the reduction (JESD alignment characters undone, columns in physical order, hot pixels masked) and a threshold on the zero-loss lane. Without the threshold the lane sum is baseline noise: 646 electrons of noise per frame on Chip A's 970, and 661 on LMTO where the lane holds 4.
- **Real noise is 1.3 to 2.0 times Poisson** for the count statistics, because the reduction sums charge and each electron deposits a different amount. Counting electrons instead would bring it to 1.0 to 1.3 times.
- **False alarms stay within about twice the budget.** Over 2,000,000 quiet frames built from measured frames: named statistics 1.0 to 2.1 times the budget, scan 1.0 to 1.8 times (upward fires dominate), zero-loss position at or below it.
- **Changes made of real electrons are all caught** (64 of 64 on LMTO, 80 of 80 on Chip A), with delays close to the trigger's own predictions: 3 to 10 ms for 10 to 15 % changes in the strong windows, 30 to 210 ms for 25 % changes in 40 to 200 eV wide core-loss windows.
- **At the real dose, weak changes take longer than the look-back used so far.** A 25 % change at 250–300 eV on LMTO takes a median 1,800 frames to detect and up to 5,000 to reach back to, against 256 frames of look-back in these runs and 896 frames of ring in the receiver setup.
- **A real change between bursts is caught in 15 frames** (2 ms): LMTO captures 1–4 have the zero-loss peak 0.7 eV lower than captures 5–10.
- **The CUDA recorder gives the same result on measured frames** (laguar, RTX 5060 Ti): 0 mismatches in 13.4 M spectrum values, the same triggers and capture as the NumPy reference, and captured raw frames identical to the source.
- **Not tested:** time correlation beyond one burst (123 frames, 13 ms). The quiet sequences draw measured frames at random.

**Trigger menu** (step 2; in the receiver on laguar, one RTX 5060 Ti, 100 Gb/s unless noted):

- **Each kind of change is caught by the quantity meant for it.** A menu of 6 named statistics and a 99-bin scan, five events in 30 s:
  - A Mn valence change is caught by a matched template 15 frames (10 ms) after it happens, against 55 frames for the L₃ position and 575 for the L₃/L₂ ratio.
  - An O K change that no named statistic watches is caught by the scan, 95 frames after it happens.
  - A thickness change fires the plasmon ratio 7 frames after it happens and vetoes the 59 other statistics it moves: no capture.
  - A ramp to +12 % over 8,000 frames is caught by the drift rule 5,759 frames after it starts, before any CUSUM.
- **The trigger arithmetic runs on the GPU and agrees with the host.** The GPU engine and the host engine gave the same events in every run (0 differences in 1.1 M frames), and the step 1 run is reproduced exactly.
- **The menu is cheap.** It adds 0.13 ms to the 2.1 ms the recorder spends on each 16-frame bucket. Maximum throughput is 223 Gb/s with the menu against 225 without. 100 Gb/s holds with no drops, also with the receiver's corrections on.
- **False alarms.** On 1.05 M quiet frames, replayed at four budgets: the named statistics come out at 1.2 to 1.4 times the budget, the scan at 0.6 to 1.0 times.

**Inside the receiver** (laguar, one RTX 5060 Ti, synthetic 1024 × 3840 frames through the real receive path):

- **A set change at a chosen place is caught.** Watching Mn L₂,₃ (636–660 eV) for a 10 % change, at 100 Gb/s (1,569 frames/s):
  - 15 % and 10 % steps are caught both ways, 103 to 239 frames (66 to 152 ms) after the step;
  - every capture holds the step;
  - an O K change outside the window is ignored, and there is no false alarm.
  - Watching Mn L₂,₃ and O K together, each window fires only on its own events.
- **The trigger sets itself up.** It learns the statistic's mean and noise, then derives its CUSUM constants from the change and a false-alarm budget.
  - Measured false alarms come out at 1.2 to 2.2 times the budget, because of the Poisson skew at 116 counts per sample.
- **The delay follows the change size, as predicted.** Over 300 s of repeated Mn L₂,₃ steps (1.03 M frames at the maximum rate):
  - every step of the tuned 10 % or more is caught (84 of 84): 20 % in a median 63 frames, 10 % in 143 to 183, close to the CUSUM's prediction;
  - 7.5 % steps are caught 42 of 43 times, in a median 307 to 343 frames;
  - 5 % steps, half the tuned change, mostly become the new baseline: 7 of 22 caught. Tuning for 5 % would catch them, at some cost in delay for larger steps.
  - One false alarm in 880,672 watched frames.
- **Cost.** The recorder adds 151 µs of GPU time per full frame on the 5060 Ti.
  - Receiver, generator and recorder together run at up to 218 Gb/s.
  - At 100 Gb/s each bucket is decided 3.7 ms after it is handed over, with no drops, also with the receiver's own corrections on (7.5 ms).
  - With everything on (generator, receiver corrections, recorder), one 5060 Ti carries one 100 GbE port, at 110 Gb/s.
- **Extrapolated to a B200.** The same receiver code ran 8.8 times faster on a B200 in this repository's benchmark (`docs/B200_SYNTHETIC_BENCHMARK_RESULTS.md`). Applying that factor, one B200 would carry all eight 100 GbE ports with corrections and recorder, with 1.35 to 1.9 times margin. A 140 GB ring there holds 1.4 s of all eight ports.

**Offline.** Two machines ran it: cisneros (RTX 2070, PCIe 3.0 x8) and laguar (RTX 5060 Ti, PCIe 5.0 x8).

- **Exact match with the reference, on both GPUs.** The CUDA recorder reproduces the NumPy reference exactly:
  - stitched spectra are bit-identical;
  - it fires the same 12 triggers and opens the same 5 capture windows;
  - the 2,787 captured raw frames are byte-identical to the source.
  - The Turing and Blackwell GPUs write identical output files, down to the last bit of the float64 window sums.
- **Detection.** All five scripted events trigger, and no trigger is unexplained.
  - Abrupt changes are caught 1 to 7 frames after onset.
  - The two weak changes (O K edge −25 %, Mn L₃ shift) are caught 111 and 127 frames after onset.
  - Every capture still starts 257 to 383 frames before the onset.
- **Speed with nothing to capture.** Both machines keep up with 12.5 GB/s, the 100 GbE line rate.
  - Each 16-frame bucket is decided 0.92 ms (median) after it lands on the RTX 2070, and 0.54 ms on the RTX 5060 Ti; p99 is 0.95 and 0.56 ms.
  - The reduction alone runs at 29 and 43 GB/s.
- **Speed with sparse events.** One 512-frame excursion every 32,768 frames, with 4.7 % of frames captured and written to disk:
  - every excursion is detected 6 frames after it starts, on both machines and at every rate;
  - on laguar, the default 64-bucket ring keeps 9 and 12.5 GB/s, from either source, with no late bucket;
  - on cisneros, 9 GB/s needs a 144-bucket ring (4.5 GB), and at 12.5 GB/s 1 % of buckets are still late with the largest ring that fits the 8 GB card.
- **The limit is the capture path: first copy-out, then the disk.**
  - On cisneros, copying captures out of the GPU runs at about 5 to 6 GB/s over PCIe 3.0 x8. While a capture is copied out, input keeps arriving, so the ring needs slack in proportion to the capture length times (input rate / copy-out rate − 1) (see *Sizing*). In the stress test that captures nearly every frame, throughput drops to 4.8 GB/s.
  - On laguar, PCIe 5.0 x8 copies captures out faster than they arrive: the stress test holds 12.5 GB/s while copying out 118 % of the frames (14.7 GB/s).
  - When the stress test's captures are also written, throughput drops to what the disk takes: 0.56 GB/s on cisneros, 2.7 to 4.1 GB/s on laguar.
- **Two GPUs in one host (laguar).** With nothing to capture, both GPUs keep 12.5 GB/s together. When both copy captures out at the same moment, the host-to-GPU input copies slow down and 6 to 11 % of buckets are late (0 to 1.3 % with GPU-resident input). Detection is unaffected.

## Contents

```
lookback/
  configs/small_lmto.json     scenario, reduction, trigger and capture parameters
  data/                       LMTO DFT-GOS spectral library; detector assets (pedestal, noise) for 256 x 3840
                              (data/measured/ is not in git: 9.8 GB, made by measured_prep.py from the burst files)
  lookback_py/
    model.py render.py simulate.py   spectrum model, raw-frame renderer, scenario -> frames.u16 + truth
    plan.py                   the plan shared by Python and CUDA (windows, weights, calibration)
    reduce_ref.py             NumPy reference reduction (bit-exact model of the CUDA kernels)
    trigger_ref.py            reference CUSUM engine and capture-window logic
    run_ref.py                runs the reference over a simulated run
    evaluate.py               parity checks, detection scoring, figures, summary tables
  cpp/
    kernels.cu kernels.cuh    X-ray veto, baseline restoration, column sums, stitching, projections
    lookback.h                plan loader, CUSUM engine and capture logic (line-by-line port of the Python)
    recorder.cu recorder.h    ring, decision / copy / writer threads, acquire-submit API
    bench.cu                  replays frames at a set rate from pinned host memory or GPU memory
  scripts/bench_cisneros.sh   benchmark matrix for cisneros
  scripts/bench_laguar.sh     benchmark matrix for laguar, including both GPUs at once
  results/                    figures, summary.md / summary.json (cisneros)
    bench/                    benchmark reports (one JSON per run, plus the validation run)
    captures_json/            capture sidecars and triggers.json from the validation run
    laguar/                   figures, summary, bench/ and evaluate.log from laguar
    rx/                       receiver runs: one folder per run (summary, figures, config, report)

  inside the receiver (../cpp_daqiri, the receiver of this repository):
    ../cpp_daqiri/rx/stem_synthetic_spectrum.cu .h   GPU generator for the synthetic 'spectrum' payload
    ../cpp_daqiri/rx/stem_lookback_tap.cpp .h        hands each gathered bucket to the recorder
    ../cpp_daqiri/rx/stem_rx_main.cpp, CMakeLists.txt, common/stem_synthetic.h   wiring, config, build option
  configs/rx_lmto.json        full-frame scenario, beam, detector, trigger (watched windows, budget) for the receiver
  configs/rx/rx_lookback_100g.yaml   receiver config: synthetic spectrum at 100 Gb/s, events, recorder settings
  lookback_py/rx_model.py     writes the generator's model and the recorder's plan for a list of watched windows
  lookback_py/rx_evaluate.py  per-run evaluation: detections, delays, false alarms, replay check, figures
  lookback_py/rx_calibrate.py false-alarm calibration: replays a quiet run at several budgets
  lookback_py/rx_delays.py    detection delay and onset error against change size
  scripts/build_rx_lookback.sh  builds the receiver with the recorder inside the receiver image
  scripts/run_rx_lookback.sh    runs it in the image (GPU, mounts, telemetry, log)
  scripts/rx_variant.py         writes a receiver config with some keys changed

  trigger menu (step 2):
  cpp/engine_core.h           the per-sample trigger step, compiled for host and GPU
  cpp/engine_test.cpp         host-only engine: features file in, fires / triggers / captures out
  configs/menus/demo.json     the demonstration menu
  configs/rx/rx_menu_100g.yaml  receiver config for the demonstration run
  lookback_py/rx_model.py --menu   builds the plan from a menu and predicts each statistic's response
  lookback_py/menu_sim.py     spectrum-level simulation of a menu (no GPU)
  lookback_py/engine_check.py compares the C++ engine with the Python reference
  lookback_py/menu_eval.py rx_menu_eval.py   per-change-point table, figures, summary for a run or a simulation
  lookback_py/rx_compare.py   compares two receiver runs (counters, triggers, captures, per-frame dumps)
  lookback_py/rx_menu_calibrate.py   false alarms against the budget: replays a quiet run at several budgets
  results/menu_sim/           simulated demonstration run and quiet run
  results/rx/menu_100g, menu_quiet_max, menu_cost, s2_regress   the step 2 receiver runs

  measured bursts:
  configs/measured_lmto.json measured_chip_a.json   geometry, reduction, windows, bursts, injected changes
  configs/menus/measured_lmto.json measured_chip_a.json   the menus; measured_replay.json for the GPU replay
  lookback_py/measured_prep.py    raw bursts -> corrected frames, hot pixels, per-frame spectra, row classes, counted spectra
  lookback_py/measured_study.py   noise against Poisson, false alarms, injected changes, burst switch; figures and summary
  lookback_py/measured_replay.py  measured frames as a recorder run; check of the CUDA recorder against NumPy
  lookback_py/measured_figs.py    explanatory figures: one raw frame and its spectrum, a change caught with its CUSUM and capture
  data/measured/lmto, chip_a      prepared data (spectra.npy, classes.npy, counted.npy, plan/; work/ holds the corrected frames)
  results/measured/lmto, chip_a   summary.md, summary.json, three figures, plan
  results/measured/replay/        parity and report of the GPU replays
  results/measured/figs/          the explanatory figures and the numbers behind them (examples.json)
```

## The simulated scenario

**Frames.**
- 256 × 3840 uint16 frames (1.97 MB), the receiver's frame width with a quarter of the rows.
- Each half has 8 reference rows (pattern, meta and 6 baseline-restoration rows) and 120 imaging rows.
- Columns: four ZLP lanes of 192 columns, then 3,072 core-loss columns.

**Run.**
- 4,096 frames, in buckets of 16 frames (31.5 MB).
- A frame period of 27.2 µs sets the dose per frame (250 pA beam), so the run is 111 ms of sensor time.
- At this frame size and period the detector produces 72 GB/s. Spread over eight 100 GbE ports that is 9 GB/s per port, close to the 71.8 Gb/s per port measured in the live FPGA keep-up test.

**Physics.**
- The spectrum comes from the project's LMTO DFT-GOS library, with plural low-loss scattering at t/λ = 0.30.
- Mn and Ti L₂,₃ have phenomenological white lines.
- Each electron deposits charge drawn from the Geant4 200 keV library.
- Detector model: gain (ZLP lanes 2.8× lower), pedestal, per-pixel read noise, global, group and row common mode, and a 12-bit ADC.

**Nuisances.**
- Beam current noise (1 % white) and drift (3 % over the run).
- ZLP drift of 0.05 eV over the run.
- X-ray hits at 0.25 per frame.

Five events are scripted. The events are illustrative: they are much denser than in a real experiment, at one every 14 to 17 ms of sensor time.

| event | onset frame | change | class |
|---|---|---|---|
| E1 | 640 | thickness step, t/λ 0.30 → 0.34 over 8 frames | physics |
| E2 | 1152 | transient: t/λ 0.18 for 4 frames (a void crossing the probe) | physics |
| E3 | 1664 | O K edge intensity −25 % (oxygen loss) | physics |
| E4 | 2304 | whole spectrum shifts +0.4 eV (high-voltage or spectrometer glitch) | instrument |
| E5 | 2944 | Mn L₃ −1.5 eV and L₃/L₂ 2.5 → 4.0 (Mn reduction) | physics |

## Reduction (every frame, on the GPU)

1. Subtract the pedestal: the dark-frame estimate, an average of 512 frames.
2. **X-ray veto** (core-loss region).
   - A pixel whose 3 × 3 sum exceeds 3,500 ADU is an X-ray hit.
   - Pixels within 4 pixels of a hit are dropped, and the column sum is divided by (1 − the dropped share of the beam's row profile).
   - The threshold sits above the largest single-electron 3 × 3 deposit (about 1,910 ADU) and above pile-up in the densest columns (about 2,600 ADU).
3. **Baseline restoration** per half, from the 6 BLR rows, per column group (4 ZLP or 16 core columns).
4. **Core-loss pixels:** values above 25 ADU are kept, capped at 3 electrons (487.5 ADU). **ZLP pixels:** analog.
5. **Column sums** over the 240 imaging rows, scaled to electrons.
   - The scales were calibrated on the first 256 frames against the simulation truth, as a short calibration acquisition would be.
   - The four ZLP lanes are added together and joined to the core columns, giving a 3,264-column stitched spectrum at 0.258 eV per column.
6. **Eleven window sums** ("projections") with fractional column weights.
   - The ZLP centroid in each frame gives an energy offset.
   - Aligned windows move with it, so energy drift and jumps do not leak into the physics statistics.

The NumPy reference does the same arithmetic in the same order: float32 or float64 exactly where the kernels use them, and sequential sums where the kernels sum sequentially. The kernels are built with `-fmad=false`. That is why the spectra agree bit for bit.

## Trigger

Each statistic is a ratio of window sums. The high-count ones are formed every frame; the edge statistics over samples of 8 frames, which makes them close to Gaussian.

| statistic | numerator / denominator | frames per sample | rules |
|---|---|---|---|
| zlp_fraction | ZLP (aligned) / total | 1 | CUSUM and fast |
| lowloss_fraction | 4–30 eV / total | 1 | CUSUM and fast |
| zlp_centroid_eV | energy-weighted ZLP / ZLP | 1 | fast only; baseline follows drift with a 16-frame time constant |
| li_k_fraction | 55–75 eV / total | 8 | CUSUM and fast |
| ti_l_fraction | 455–470 eV / total | 8 | CUSUM and fast |
| o_k_fraction | 535–575 eV / total | 8 | CUSUM and fast |
| mn_l_fraction | 636–660 eV / total | 8 | CUSUM and fast |
| mn_l3_centroid_eV | energy-weighted 636–646 eV / 636–646 eV | 8 | CUSUM and fast |

For each statistic:

- **Learning.** The first 256 frames give a mean and variance.
- **Detection.** z = (x − μ)/σ, clipped at ±8, feeds a two-sided CUSUM (k = 0.25, h = 22).
  - A fast rule fires when |z| > 10 on 2 samples in a row.
- **Baseline.** It follows slow drift with a 2,048-frame EWMA. It is frozen while a CUSUM is above a third of h or |z| ≥ 5.
  - With `freeze_variance: false` (the receiver runs), only the mean is frozen and the variance keeps updating. Freezing it too skips exactly the samples of every excursion, which biases σ about 6 % low and roughly doubles the false-alarm rate (see *False alarms against the budget*).
- **After a trigger.** The statistic skips 16 frames, then relearns for 256.
- **Onset estimate.** The frame after the CUSUM was last at zero, or the first frame of the run of large |z|.

A trigger at frame t asks for raw frames [min(t − 384, onset − 32), t + 128]. A trigger whose window starts no later than one frame after the open capture's end extends that capture.

**Tuning to a change** (used in the receiver runs). Instead of a fixed k and h, a statistic can be given the relative change it should catch (`change`, for example 0.10), and the plan a false-alarm budget (`false_alarm_frames`: frames per false alarm, shared by both directions of every such statistic). At the end of each learning phase the engine computes:

- **k** = change · |μ| / (2σ): half the change, in units of the learned per-sample noise. This is the reference value that makes the CUSUM optimal for that change.
- **h** from the budget, with Siegmund's approximation of the CUSUM's run length:
  - ARL(δ) ≈ (e^(−2(δ−k)b) + 2(δ−k)b − 1) / (2(δ−k)²), with b = h + 1.166.
  - h solves ARL(0) = 2 · n · F / m samples, for n tuned statistics, budget F and m frames per sample.
- **Expected delay at the nominal change**: ARL(2k) · m frames.

`lookback_py/rx_model.py` prints the values it expects from the model. The C++ engine (`lookback.h`) and the Python reference (`trigger_ref.py`) both do this. Statistics without a change keep the fixed k and h.

## Recorder

```
 producer (receiver thread)            GPU                                   host
 acquire(seq) ──────────────► ring slot (64 buckets × 16 frames, 2 GB)
 fill the slot on its stream    (DAQIRI assembly / D2D copy / H2D copy)
 submit(seq) ───────────────► reduce kernels ─► spectra, projections ─D2H─► result ring (32,768 frames)
                                                                               │
                                                     decision thread: CUSUM per frame, open or extend
                                                     capture windows, hold the ring slots they need
                                                                               │
                              held slots ─D2H, one frame per copy (copy thread)─► pinned staging
                                                                               │
                                                     writer thread: capture_NNN.u16 (+ fdatasync),
                                                     spectra and projections around it, JSON sidecar
```

```cpp
lookback::Recorder rec(plan, options);
for (int64_t seq = 0;; ++seq) {
    uint16_t* dst = rec.acquire(seq, stream);  // ring slot for bucket seq; waits while it is still needed
    // fill dst on `stream`: DAQIRI assembly, or a device-to-device copy of the receiver's slot
    rec.submit(seq, nframes, stream, t_due);   // the reduction is queued after the fill on `stream`
}
rec.finish();
```

The API mirrors the receiver's `BurstWriter` reserve/submit split.

**Slot reuse.**
- A slot can be reused only once its bucket has been decided and no capture holds it.
- The producer may run at most 8 buckets ahead of the decision thread. Without this limit, an unpaced producer overwrote the look-back before the trigger could claim it.
- Look-back depth: (64 − 8) × 16 = 896 frames.

**Threads.**
- **Decision thread.** It waits for each bucket's results by polling a CUDA event, runs the CUSUM frame by frame, and holds every slot inside a capture window.
- **Copy thread.** It copies held buckets to pinned memory and releases them.
  - It copies one frame at a time. A copy engine runs one copy at a time, and a whole 31.5 MB bucket takes about 5 ms over PCIe 3.0 x8. With whole-bucket copies, each bucket's small result copy waited behind a capture copy, the 8 in-flight buckets queued up, and p99 decision latency reached 32 to 38 ms. Per-frame pieces brought it to 1.2–1.3 ms wherever the ring was deep enough.
- **Writer thread.** It writes the raw frames, plus spectra and projections from 4,096 frames before the trigger to the end of the capture, taken from the host result ring.

**Memory.**
- Device ring: 2.0 GB.
- Pinned host memory: result ring 0.43 GB; staging 1.0 GB (32 buckets), or 4.0 GB (128 buckets) in the sparse-event runs.

### Sizing

While a capture is copied out at rate B_out, input keeps arriving at B_in. Let:

- R = ring buckets;
- L = look-back buckets (24 here);
- I = buckets in flight (8);
- C = buckets captured in one burst.

The producer never waits for a slot if

    R ≥ L + I + 1 + C · max(0, B_in / B_out − 1)

On cisneros, B_out is about 5 to 6 GB/s. On laguar it is at least 14.7 GB/s, the rate the stress test copied out with no late bucket. In the sparse-event benchmark, the four excursions captured 6,167 frames: about 1,500 frames, or 96 buckets, each.

| machine | input rate | ring the rule asks for | measured |
|---|---|---|---|
| cisneros | 9 GB/s | 80–110 buckets | 64 buckets: 4 % late; 144: none late |
| cisneros | 12.5 GB/s | 140–180 buckets | 64: 9.5 % late; 144: 4 %; 176, most of the 8 GB card: 1 % |
| laguar | 9 and 12.5 GB/s | 33 buckets (B_out > B_in) | 64: none late |

Two more conditions:

- Staging must hold the largest burst of captures (4 GB here).
- The disk must keep up with the average capture rate. A 4 GB write with fdatasync gave 0.69 and 0.79 GB/s on cisneros, and 3.3 GB/s on laguar's 9100 PRO.

On the IGX nodes, B_out is whatever the GPU-to-host path delivers. If it exceeds the input rate, the ring only needs L + I + 1, as laguar shows.

The rule assumes the copy-out has the host to itself. With two GPUs in one host copying out at the same moment, laguar's input copies slowed down instead (see *Two GPUs at once*).

## Validation

The run is one pass over the 4,096 scenario frames, unpaced, from pinned host memory, with every result dumped and the captures written. `evaluate.py` compares it with the NumPy reference and with the simulation truth. The tables below are from cisneros. laguar's run gave the same tables and byte-identical output files (see *laguar* under *Benchmarks*).

| quantity | count | result |
|---|---|---|
| stitched spectra | 13,369,344 values | bit-identical |
| projections (float64) | 11 per frame | max relative difference 1.1e-12 |
| ZLP alignment offset | every frame | max difference 2.2e-16 eV |
| X-ray hot pixels | 14,157 | identical in every frame |
| triggers | 12 | identical |
| capture windows | 5 | identical |
| captured raw frames | 2,787 | byte-identical to the source |
| spectra saved with the captures | 9,818 | identical to the reference |

The projections differ only in the last bits, because the kernels sum the weighted columns as a parallel reduction.
- Most agree to within 4e-14 (relative).
- The 1.1e-12 is the energy-weighted ZLP sum, whose value is close to zero.

The trigger statistics come out identical. The Python engine, run on the GPU's projections, gives the GPU's triggers exactly.

| event | change | first trigger (delay) | statistic (rule) | onset estimate error | frames kept before onset | statistics that fired |
|---|---|---|---|---|---|---|
| E1 | thickness step | 647 (7) | zlp_fraction (CUSUM) | 0 | 377 | zlp, low-loss, Li K, Ti L, O K, Mn L fractions |
| E2 | 4-frame transient | 1153 (1) | zlp_fraction (fast) | 0 | 383 | zlp, low-loss fractions |
| E3 | O K −25 % | 1791 (127) | o_k_fraction (CUSUM) | 16 | 257 | O K, Mn L fractions |
| E4 | +0.4 eV jump | 2305 (1) | zlp_centroid_eV (fast) | 0 | 383 | ZLP centroid only |
| E5 | Mn L₃ shift | 3055 (111) | mn_l3_centroid_eV (CUSUM) | 0 | 273 | Mn L₃ centroid only |

Every trigger is attributed to an event. Things to note:

- **E4 trips only the instrument statistic.** The aligned windows move with the ZLP, so the energy jump does not leak into the physics statistics. Before `zlp_fraction` used the aligned ZLP window, it fired falsely at frame 2527.
- **Mn L fires at E3.** The 636–660 eV window has no background subtraction, so it sits on the O K post-edge tail and drops with it.
- **Mn L fires late for E1.** It fires at 1215, 575 frames after E1: its CUSUM climbs slowly through the small change E1 makes to it. The onset estimate ties it to E1.
- **Thin margin on Li K.** Li K's downward CUSUM drifted to about 21 of 22 before E1, and to about 18 near the end of the run, with no event. The threshold is not tuned for a false-alarm rate (see *Limitations*).
- **Overlapping captures.** Captures 0 and 1 overlap by 151 frames, and captures 2 and 3 by 15 (see *Limitations*).

![Statistics per sample with their baselines, triggers and captured stretches](results/fig_statistics.png)

![CUSUM paths against the threshold](results/fig_cusum.png)

The next figure shows what each event does to the spectrum: the mean over 256 frames after the event minus the mean over 256 before, against the simulation's expectation. E4 has no truth curve, because the simulation stores expected spectra per specimen state at zero energy offset.

![Mean spectrum change at each event, measured vs truth](results/fig_events.png)

## Benchmarks

`lookback_bench` replays simulated frames into the recorder.

**Sources.** These are the two ways DAQIRI delivers a bucket:
- `h2d`: buckets in pinned host memory, copied host to GPU (DAQIRI's `host_pinned` mode);
- `d2d`: buckets already in GPU memory (GPUDirect), copied device to device into the ring, as `process_slot` would.

**Pacing.** Each bucket is due at a fixed time. The rates are:
- 5 GB/s, for the host source on cisneros, below the 6.3 GB/s its PCIe 3.0 x8 link carries;
- 9 GB/s, the per-port rate in the live FPGA keep-up test;
- 12.5 GB/s, the 100 GbE line rate;
- unpaced.

**Scenarios.**
- **No events:** a quiet 384-frame stretch, looped. It never triggers.
- **Sparse events:** the quiet stretch, with frames 640–1151 spliced in every 32,768 frames. That is the E1 thickness step, then a step back after 512 frames. Captures are written to the NVMe and deleted after each run.
- **Stress:** frames 1024–2047 (E2, E3, and the loop seam), looped. The capture windows then cover every frame, some of them twice.
- **Both GPUs at once** (laguar only): one recorder per GPU, started together, with no events and with sparse events.

**Metrics.**
- **Late bucket:** the producer is more than one bucket period behind schedule. In the receiver, DAQIRI's own buffers would have to absorb that delay, or packets would be lost.
- **Decision latency:** from the end of a bucket's fill to the end of its CUSUM step.

### cisneros: RTX 2070, PCIe 3.0 x8

| run | achieved GB/s | buckets late | latency p50 / p99 (ms) | frames captured | GB written |
|---|---|---|---|---|---|
| **no events** | | | | | |
| host → GPU, 5 GB/s | 5.00 | 0 / 2048 | 0.93 / 0.95 | 0 | 0 |
| host → GPU, unpaced | 6.32 | – | 0.96 / 1.19 | 0 | 0 |
| GPU-resident, 9 GB/s | 9.00 | 0 / 4096 | 1.16 / 1.19 | 0 | 0 |
| GPU-resident, 12.5 GB/s | 12.50 | 0 / 4096 | 0.92 / 0.95 | 0 | 0 |
| GPU-resident, unpaced | 28.94 | – | 8.14 / 8.23 | 0 | 0 |
| **sparse events, captures written** | | | | | |
| host → GPU, 5 GB/s, ring 64 | 5.00 | 0 / 4096 | 0.92 / 1.19 | 3.8 % | 4.9 |
| GPU-resident, 9 GB/s, ring 64 | 9.00 | 346 / 8192 | 1.14 / 8.09 | 4.7 % | 12.1 |
| GPU-resident, 9 GB/s, ring 144 | 9.00 | 0 / 8192 | 1.14 / 1.26 | 4.7 % | 12.1 |
| GPU-resident, 12.5 GB/s, ring 64 | 12.50 | 781 / 8192 | 0.93 / 8.20 | 4.7 % | 12.1 |
| GPU-resident, 12.5 GB/s, ring 144 | 12.50 | 333 / 8192 | 0.93 / 8.13 | 4.7 % | 12.1 |
| GPU-resident, 12.5 GB/s, ring 176 | 12.50 | 78 / 8192 | 0.93 / 1.23 | 4.7 % | 12.1 |
| **stress** | | | | | |
| host → GPU, 5 GB/s | 4.83 | 446 / 1024 | 1.14 / 1.32 | 95 % | – |
| GPU-resident, 9 GB/s | 4.82 | 3964 / 4096 | 1.04 / 2.37 | 118 % | – |
| GPU-resident, 12.5 GB/s | 4.83 | 3984 / 4096 | 1.06 / 2.39 | 118 % | – |
| GPU-resident, 9 GB/s, captures written | 0.56 | 895 / 1024 | 0.98 / 2.40 | 112 % | 36.2 |

![Throughput, latency, late buckets and capture load for every run](results/fig_bench.png)

Every run's full report is in `results/bench/`. `results/summary.md` has more columns.

**With nothing to capture, the recorder keeps every paced rate, with a p99 latency of 1.2 ms or less.**
- Unpaced, the host source stops at the PCIe ceiling (6.3 GB/s).
- The GPU-resident source reaches 29 GB/s, one 31.5 MB bucket every 1.1 ms: about 0.9 ms of reduction kernels on the RTX 2070, plus the device-to-device fill.
- Unpaced latency (8 ms) is the queue of 8 buckets in flight, not processing time.

**Sparse events: detection holds at full rate.**
- In every run, every excursion triggered 6 frames after it started.
- The steps back were detected too, and there were no unattributed triggers.
- The writer averaged 0.42 GB/s (12.1 GB in 28.6 s at 9 GB/s), within the disk's 0.69–0.79 GB/s. 4 GB of staging never filled.
- The ring depth decides whether the producer keeps pace.
  - At 9 GB/s with the default 64 buckets, 4 % of buckets were late. The producer waited up to 134 ms for a slot; at 9 GB/s that is 1.2 GB of input DAQIRI would have had to hold.
  - 144 buckets removed all lateness.
  - At 12.5 GB/s, 176 buckets (5.5 GB of the 8 GB card) still left 1 % late.
  - The *Sizing* rule accounts for all three.
- **Copying captures out in pieces matters.**
  - With whole-bucket copies, the same sparse runs had a p99 latency of 32 to 38 ms and more late buckets (443 and 936).
  - With per-frame pieces: 1.3 ms where the ring was deep enough, and 8 ms where the producer had to catch up after a stall.

**Stress: throughput falls to the capture path.**
- With nearly every frame captured, the recorder runs at the copy-out rate: 4.8 GB/s over this link.
- With the captures also written, it runs at the disk rate: 0.56 GB/s.
- Decision latency stays at 1 to 2.4 ms. Only the producer waits: the trigger keeps up.
- The 118 % is frames captured twice by overlapping windows.

### laguar: RTX 5060 Ti, PCIe 5.0 x8

The same code, built for sm_120, ran on the same simulated run, copied from cisneros and checked by MD5. The strata LLM server was stopped, so both GPUs were free. Captures went to the 9100 PRO on `/data` and were deleted after each run. Single-GPU runs used GPU 0.

**Validation.** GPU 0 reproduced the cisneros validation exactly: the same parity table and the same detection table. Its dump files (spectra, float64 window sums, alignment offsets, X-ray counts, triggers) and its five capture files have the same MD5 sums as the RTX 2070's. Only the wall-clock times in the capture log differ. A fixed summation order and `-fmad=false` make the arithmetic independent of the GPU generation.

| run | achieved GB/s | buckets late | latency p50 / p99 (ms) | frames captured | GB written |
|---|---|---|---|---|---|
| **no events** | | | | | |
| host → GPU, 9 GB/s | 9.00 | 0 / 4096 | 0.53 / 0.54 | 0 | 0 |
| host → GPU, 12.5 GB/s | 12.50 | 0 / 4096 | 0.53 / 0.54 | 0 | 0 |
| host → GPU, unpaced | 28.72 | – | 0.56 / 0.57 | 0 | 0 |
| GPU-resident, 9 GB/s | 9.00 | 0 / 4096 | 0.55 / 0.56 | 0 | 0 |
| GPU-resident, 12.5 GB/s | 12.50 | 0 / 4096 | 0.54 / 0.56 | 0 | 0 |
| GPU-resident, unpaced | 43.37 | – | 5.48 / 5.52 | 0 | 0 |
| **sparse events, captures written, ring 64** | | | | | |
| host → GPU, 9 GB/s | 9.00 | 0 / 8192 | 0.53 / 0.57 | 4.7 % | 12.1 |
| host → GPU, 12.5 GB/s | 12.50 | 0 / 8192 | 0.53 / 0.60 | 4.7 % | 12.1 |
| GPU-resident, 9 GB/s | 9.00 | 0 / 8192 | 0.55 / 0.60 | 4.7 % | 12.1 |
| GPU-resident, 12.5 GB/s | 12.50 | 0 / 8192 | 0.55 / 0.61 | 4.7 % | 12.1 |
| **stress** | | | | | |
| host → GPU, 9 GB/s | 9.00 | 0 / 4096 | 0.54 / 0.62 | 118 % | – |
| host → GPU, 12.5 GB/s | 12.50 | 0 / 4096 | 0.54 / 0.62 | 118 % | – |
| GPU-resident, 9 GB/s | 9.00 | 0 / 4096 | 0.55 / 0.65 | 118 % | – |
| GPU-resident, 12.5 GB/s | 12.50 | 0 / 4096 | 0.57 / 0.64 | 118 % | – |
| GPU-resident, 9 GB/s, captures written | 4.09 | 848 / 1024 | 0.55 / 1.44 | 112 % | 36.2 |
| GPU-resident, 12.5 GB/s, captures written | 2.70 | 880 / 1024 | 0.55 / 1.44 | 112 % | 36.2 |

![laguar: throughput, latency, late buckets and capture load for every run, including both GPUs at once](results/laguar/fig_bench.png)

Every run's report is in `results/laguar/bench/`, and `results/laguar/summary.md` has more columns.

**Copy-out is no longer the limit.** This link carries 28.7 GB/s host to GPU, and capture copy-out stays ahead of the input.
- The stress test holds 9 and 12.5 GB/s from either source with no late bucket. At 12.5 GB/s it copies out 118 % of the frames: 151.9 GB in 10.3 s, or 14.7 GB/s.
- Sparse events at 9 and 12.5 GB/s, from either source, leave no bucket late with the default 64-bucket ring. On cisneros the same runs needed 144 buckets at 9 GB/s, and 176 were not enough at 12.5 GB/s.
- This is what *Sizing* predicts when B_out exceeds B_in: the ring needs only L + I + 1 = 33 buckets.

**Decision latency is about 0.55 ms.** The RTX 5060 Ti handles a bucket in 0.51 to 0.57 ms, against 0.92 to 1.15 ms on the RTX 2070.
- The p99 stays at or below 0.65 ms in every single-GPU run that keeps its rate.
- Unpaced, the GPU-resident source reaches 43 GB/s. Its 5.5 ms latency is again the queue of 8 buckets in flight.

**Detection holds at full rate.** Every sparse run, including the two-GPU runs below, detected all 4 excursions 6 frames after they started. All 3 steps back inside the run were seen (the fourth falls at the run's end), and no trigger was unattributed.

**The disk is next.** With the stress test's captures also written, throughput falls to what the 9100 PRO takes.
- At 9 GB/s the writer wrote 36.2 GB in 8.4 s (4.3 GB/s), and the input ran at 4.09 GB/s.
- At 12.5 GB/s, run straight after, it wrote at 2.5 GB/s, and the input ran at 2.70 GB/s.
- In both runs the copy thread waited for staging 1,015 times (6.2 and 11.5 s in total), so the disk set the pace, not the GPU or the link. A 4 GB `dd` with fdatasync gave 3.3 GB/s.

### Two GPUs at once (laguar)

Each GPU ran its own recorder on its own stream, and the two started together, as two receivers sharing one host would run. The excursions are injected at the same frames on both GPUs, so both copy captures out at the same moment. In the receiver that is the expected case: a capture window spans buckets on most or all ports.

| run | GPU 0 | GPU 1 |
|---|---|---|
| host → GPU, unpaced, no events: achieved | 24.75 GB/s | 24.75 GB/s |
| host → GPU, 12.5 GB/s, no events: buckets late | 0 / 4096 | 0 / 4096 |
| host → GPU, 12.5 GB/s, sparse events: buckets late | 509 / 8192 (6.2 %) | 912 / 8192 (11 %) |
| GPU-resident, 12.5 GB/s, sparse events: buckets late | 0 / 8192 | 106 / 8192 (1.3 %) |

- **The input alone is fine.** Unpaced, the two links together draw 49.5 GB/s from host memory (one GPU alone: 28.7 GB/s). At 12.5 GB/s each, no bucket is late.
- **Simultaneous copy-outs slow the input copies.** With host-memory input, the host-to-GPU fills slowed while captures were copied out: p99 fill time 4.5 ms, against 1.9 ms with one GPU, while a bucket is due every 2.5 ms.
  - The producer may run only 8 buckets ahead of the decisions, so each slow fill put it further behind: up to 110 ms on GPU 0 and 243 ms on GPU 1. It caught up after each burst.
  - GPU 1 also waited up to 155 ms for a free ring slot.
- **GPU-resident input suffers less.** Only GPU 1 fell behind: 106 buckets, at most 95 ms, after a 58 ms wait for a slot.
- **What it means.** Each link is full duplex and carries the same load without trouble when its GPU runs alone, so the shared part is the host: both inputs, both copy-outs and the disk writes pass through host memory.
  - At 12.5 GB/s, 243 ms is 3 GB that DAQIRI's buffers would have to hold.
  - Pacing the capture copy-out at the rate *Sizing* asks for, instead of copying as fast as possible, should leave room for the input. This is not tried here.
- Detection was unaffected: every excursion was found 6 frames after it started, on both GPUs.

### cisneros and laguar side by side

| | cisneros: RTX 2070, PCIe 3.0 x8 | laguar: RTX 5060 Ti, PCIe 5.0 x8 |
|---|---|---|
| output against the NumPy reference | exact | exact; files identical to cisneros |
| GPU time per 31.5 MB bucket (p50) | 0.92–1.15 ms | 0.51–0.57 ms |
| reduction alone (GPU-resident, unpaced) | 28.9 GB/s | 43.4 GB/s |
| host → GPU, unpaced | 6.3 GB/s | 28.7 GB/s; 24.75 each with both GPUs |
| no events, 12.5 GB/s: latency p50 / p99 | 0.92 / 0.95 ms | 0.54 / 0.56 ms |
| sparse events, 12.5 GB/s, ring 64: buckets late | 781 / 8192 | 0 / 8192 |
| stress, 12.5 GB/s, captures not written: achieved | 4.83 GB/s | 12.50 GB/s |
| stress, 9 GB/s, captures written: achieved | 0.56 GB/s | 4.09 GB/s |
| disk, 4 GB `dd` with fdatasync | 0.69–0.79 GB/s | 3.3 GB/s |

## Inside the receiver (DAQIRI, synthetic source)

The recorder also runs inside the DoEELS receiver itself: `stem_daqiri_rx` from this repository's `cpp_daqiri/`, with DAQIRI pinned at 3cce706, on one RTX 5060 Ti in laguar. In `source: synthetic` mode the receiver makes its packets on the GPU and sends them through its real receive path at a set rate or as fast as it can: header decoding, packet admission, and the gather of 960 tile packets into each 1024 × 3840 frame. No NIC is involved. The modified receiver is in `receiver/`; the holohub tree itself was not changed.

**What was added to the receiver.**
- **A spectrum payload** (`payload_pattern: spectrum`, `rx/stem_synthetic_spectrum.cu`).
  - Before each batch of packets is admitted, a kernel writes simulated detector data into them: pedestal + gain × Poisson(expected electrons) + read noise, with a fresh random draw for every pixel of every frame.
  - The expected electrons come from the prototype's LMTO spectrum model, here for full 1024 × 3840 frames at 250 pA: 42,442 electrons per 27.2 µs frame, spread over the rows with a Gaussian beam profile (σ = 48 rows).
  - Events in the YAML scale the spectrum in an energy window, or switch to another scene, for a range of frames, once or periodically.
- **A look-back tap** (`rx/stem_lookback_tap.cpp`).
  - Once a bucket is gathered, `FramePipeline` acquires a slot of the recorder's GPU ring, copies the bucket into it on the receiver's stream, and submits it.
  - The recorder then reduces, decides and captures exactly as in the offline prototype. The receiver does not wait for the decision.
- **The model and the plan**: `lookback_py/rx_model.py` writes the files the generator reads and the recorder's plan to match, including the trigger.

**The trigger: a set change at a chosen place in the spectrum.**
- The trigger is a list of watched windows, each with the relative change it should catch. For example, `--watch mn_l:636:660:0.10` means a 10 % change in the share of counts that fall in 636–660 eV.
- Each window becomes a statistic: window counts / total counts, summed over samples of 8 frames.
- After learning a statistic's mean and noise, the engine tunes its CUSUM itself (see *Tuning to a change* under *Trigger*):
  - k from the change;
  - h from a false-alarm budget, here one false alarm per 10⁷ frames (1.8 hours at 100 Gb/s), shared by all watched windows.
- Windows, changes and the budget live in the plan directory, so changing them needs no rebuild.

**Setup.**
- GPU 0 of laguar, with 16-frame buckets.
- A 64-bucket ring: 8.05 GB, holding 896 frames of look-back.
- 40 buckets of pinned staging (5.0 GB). Captures are written to `/data`.
- Each 100 Gb/s run is 30 s: 47,072 frames, 1,569 frames/s, with four events:

| event | frames | change in the generated spectrum |
|---|---|---|
| mn_up_15pct | 4,000–7,000 | 636–660 eV × 1.15 |
| o_down_15pct | 13,000–16,000 | 532–575 eV × 0.85 |
| mn_up_5pct | 22,000–25,000 | 636–660 eV × 1.05 |
| mn_down_10pct | 31,000–34,000 | 636–660 eV × 0.90 |

### Detection: watching Mn L₂,₃ for a 10 % change

![Mn L watch](results/rx/mn_100g/fig_rx_timeline.png)

| event | step | change of mn_l | expected delay (frames) | trigger frame | delay (frames / ms) | onset error (frames) | captured |
|---|---|---|---|---|---|---|---|
| mn_up_15pct | entry | +15.0 % | 101 | 4103 | 103 / 66 | +16 | yes |
| mn_up_15pct | exit | −13.0 % | 97 | 7119 | 119 / 76 | −32 | yes |
| o_down_15pct | entry, exit | 0.0 % | – | none (correct) | | | |
| mn_up_5pct | entry | +5.0 % | 1,208 | missed | | | |
| mn_down_10pct | entry | −10.0 % | 155 | 31103 | 103 / 66 | 0 | yes |
| mn_down_10pct | exit | +11.1 % | 176 | 34239 | 239 / 152 | −32 | yes |

- **What it catches.** The 15 % and 10 % steps are caught both ways, 103 to 239 frames (66 to 152 ms) after the step. The expected delay comes from the tuning in effect at the time.
- **Onset.** The CUSUM's onset estimate falls within 32 frames of the true step.
  - A capture keeps frames [min(t − 256, onset − 32), t + 128] around a trigger at frame t.
  - Every capture therefore holds its step, with 64 to 153 frames before it.
  - The fewest, 64, are for the slowest detection (239 frames), where the onset term set the start.
- **Outside the window.** The O K change is ignored.
- **The 5 % step**, half the tuned change, is not caught within its 3,000 frames. For that size the expected delay is about 1,200 frames, with a long tail; see *Delay against change size*.
- **Cross-check.** Replaying the Python reference engine on the projections the recorder dumped gives triggers on exactly the same frames, in every run.
- **Learning length matters.** A first run learned for 256 frames (32 samples) instead of 1,024 and had one false alarm, 1,100 frames after a re-learn.
  - 32 samples pin σ only to about ±12 %. An underestimated σ inflates k and lowers h; that re-learn gave k = 0.73 against the true 0.54.
  - Measured on this run's quiet stretches, 32-sample estimates of k span 0.46–0.65 (10th to 90th percentile), and 128-sample estimates 0.49–0.58.
  - Learning and re-learning therefore take 1,024 frames (0.65 s at 100 Gb/s), plus 16 frames to settle after a trigger. The statistic is blind for that time.
- **Noise model.** The noise in the watched statistic is exactly the Poisson prediction: 9.27 % per 8-frame sample measured, 9.30 % expected, and no correlation between frames.

![capture contents](results/rx/mn_100g/fig_rx_capture.png)

### Two windows at once

Mn L₂,₃ (636–660 eV) and O K (532–575 eV) were watched together, each for a 10 % change, sharing the false-alarm budget. Each window fires only on its own events: Mn L on the Mn steps, O K on the O K step, both on the way in and on the way out. All six steps of the 10 % and 15 % events are caught, and there is no false alarm.

| event | step | trigger | delay (frames) | onset error |
|---|---|---|---|---|
| mn_up_15pct | entry / exit | mn_l | 119 / 119 | +16 / −32 |
| o_down_15pct | entry / exit | o_k | 119 / 71 | −8 / 0 |
| mn_up_5pct | entry | missed | | |
| mn_down_10pct | entry / exit | mn_l | 111 / 239 | 0 / −32 |

![two windows](results/rx/two_100g/fig_rx_timeline.png)

### False alarms against the budget

A 120 s run with no events (seed 2, maximum rate, 411,568 frames) never triggered. At the 10⁷-frame budget, 0.04 false alarms were expected.

To test the budget at rates that can be counted, the Python engine replayed the run's dumped projections at budgets from 10³ to 10⁷ frames. The engine fires on the receiver's frames exactly, so the replay stands in for the receiver.

![false-alarm calibration](results/rx/quiet_max/fig_rx_false_alarms.png)

| budget (frames per false alarm) | 10³ | 3·10³ | 10⁴ | 3·10⁴ | 10⁵ | 3·10⁵ | 10⁶ | 10⁷ |
|---|---|---|---|---|---|---|---|---|
| h | 3.5 | 4.5 | 5.6 | 6.6 | 7.5 | 8.8 | 10.5 | 11.8 |
| expected | 182 | 93 | 36 | 13 | 4.0 | 1.4 | 0.4 | 0.04 |
| measured | 220 | 127 | 50 | 22 | 9 | 3 | 1 | 0 |
| measured with σ frozen during excursions | 239 | 163 | 88 | 47 | 15 | 5 | 2 | 0 |

- **The h formula is right.** On Gaussian samples with the true mean and σ, it gives 0.91 to 0.96 times the budget.
- **Freezing σ was the main error.** It biased σ 6 % low and gave 1.5 to 3.9 times the budget, more at larger h (bottom row). With σ always updating (the *measured* row), the learned σ is within 0.2 % of the truth.
- **What remains**, 1.2 to 2.2 times the budget and growing with h, is mostly upward and comes from the statistic itself.
  - With the true mean and σ, the same data give 1.3 to 2.2 times the budget.
  - At 116 counts per sample the window count is Poisson, with a skewness of 0.10, and the Gaussian formula underestimates its upper tail.
  - Re-estimating μ and σ from 128 samples after each trigger adds a little.
  - The data themselves are clean: the counts have Poisson variance at every block size from 8 to 4,096 frames, with no correlation between frames at any lag tested, including the generator's 128-frame packet cycle.
- **In practice:** set the budget about 2 to 3 times tighter than the rate you will accept, or watch wider windows. A skew-corrected h per direction, from the known counts per sample, would close the gap.

### Delay against change size

A 300 s run at the maximum rate (seed 4, 1,025,216 frames at 3,417 frames/s, 218 Gb/s) repeats a 48,000-frame cycle 21 to 22 times. In each cycle the Mn L₂,₃ window (636–660 eV) is scaled by 1.05, 1.075, 1.10 and 1.20, each for 3,000 frames and each followed by 9,000 quiet frames. The trigger is the one above: tuned for a 10 % change, with a budget of one false alarm per 10⁷ frames. Captures were copied to host memory but not written to disk.

![delay against change size](results/rx/steps_max/fig_rx_delays.png)

| step | change of mn_l | caught | delay, median (frames) | delay, mean (frames) | predicted mean (frames) | onset error, median (frames) | captures holding the step |
|---|---|---|---|---|---|---|---|
| × 1.20, in | +19.9 % | 21 / 21 | 63 | 66 | 64 | 0 | 21 |
| × 1.20, out | −16.6 % | 21 / 21 | 63 | 71 | 69 | 0 | 21 |
| × 1.10, in | +10.0 % | 21 / 21 | 183 | 209 | 177 | 0 | 20 |
| × 1.10, out | −9.1 % | 21 / 21 | 143 | 176 | 195 | 0 | 20 |
| × 1.075, in | +7.5 % | 22 / 22 | 307 | 375 | 340 | +32 | 14 |
| × 1.075, out | −7.0 % | 20 / 21 | 343 | 491 | 389 | +40 | 13 |
| × 1.05, in | +5.0 % | 7 / 22 | 455 | 720 | 1,443 | +88 | 2 |
| × 1.05, out | −4.7 % | 4 / 7 | 255 | 317 | 1,599 | +72 | 2 |

- **How to read the table.**
  - The predicted mean is Siegmund's approximation for each step's own tuning (the k, h, μ and σ in effect when the step happened), averaged over the row.
  - A way out counts only when the way in was caught. Otherwise the trigger never re-learned at the raised level, and the way out just returns the statistic to the baseline it still holds.
  - Each way out is measured against the baseline re-learned at the raised level, so the fall from × 1.10 is −9.1 % of that level, with that level's noise.
- **At the tuned change and above, every step is caught, at the predicted delay.**
  - All 84 steps of 10 % and 20 % are caught: 20 % in a median 63 frames (40 ms at 100 Gb/s), 10 % in 143 to 183 frames (91 to 117 ms).
  - The mean delays are within 20 % of the prediction, with about 21 steps per row.
- **7.5 %, three-quarters of the tuned change,** is caught 42 of 43 times, in a median 307 to 343 frames, with a tail to 1,800 frames.
- **Onset.**
  - For steps of 10 % and more, the median onset error is 0 frames, and 82 of 84 captures hold their step.
  - For 7.5 % the CUSUM returns to zero more often after the step, so its onset estimate comes late: median +32 to +40 frames, with a tail to +1,230. Only 27 of 42 captures hold the step.
  - A capture misses its step when the onset estimate is more than 32 frames late (`onset_margin_frames`) and the delay exceeds 256 frames (`pre_frames`). A larger `pre_frames` would keep them, as long as the ring reaches back that far.
- **Half the tuned change (5 %) mostly becomes the new baseline.**
  - k is half the tuned change, so a 5 % step moves z by about k, and the CUSUM gains nothing on average: it wanders like a random walk. Without the baseline moving, it would take 1,400 to 1,600 frames on average, with a long tail.
  - Meanwhile the 2,048-frame EWMA baseline follows the new level whenever both CUSUMs are below a third of h, which for a walk with no drift is most of the time. Within a few thousand frames the step has become the baseline.
  - 7 of 22 steps were caught, and they are the quick ones: a median 455 frames, against 1,443 predicted.
  - To catch 5 % steps, tune for them (`--watch mn_l:636:660:0.05`): k = 0.28 and h = 22.0, for a predicted 614 frames at 5 %. Larger steps then take longer: 216 frames at 10 % instead of 171, and 94 at 20 % instead of 60. A longer `ewma_frames` or a lower `baseline_freeze_fraction` would also keep the baseline from following a slow catch.
- **Steps too close together interfere.** In a first version of this run (120 s, seed 3) the events were 1,500 frames apart, less than one EWMA time constant, and the 7.5 % rises were caught only 8 of 26 times.
  - Each 7.5 % rise came soon after a 5 % step that had not been caught. The baseline had partly followed that step and had not yet come back down, so the rise was measured from a raised level.
  - Each step now follows 9,000 quiet frames (4.4 EWMA time constants), and the 7.5 % rises are caught 22 of 22 times.
- **One false alarm** in 880,672 watched frames (the rest were learning): downward, at frame 43,551, 464 frames after a re-learn ended.
  - 0.09 were expected at the budget, or about 0.2 with the excess measured above. The chance of at least one is 8 to 18 %.
- **Load.** 138 captures (60,423 frames, 475 GB) were copied from the GPU at 1.6 GB/s on average, with no staging waits, no incomplete frames and no drops.
  - Each bucket was decided 5.8 ms (p50) and 13.2 ms (max) after it was handed over.
  - The tap waited for a free ring slot at most 1.25 ms in the 300 s.

### Throughput and GPU cost

Each run below is 15 s at the maximum rate on one RTX 5060 Ti, with one receiver and 16-frame buckets. In the first three rows, each row adds one component to the row above it. "Corrections" are the receiver's own correction kernels: dark subtraction, pixel mask, grouped BLR and two-sided dynamic column mask.

| run | Gb/s | full frames/s | GPU time per frame |
|---|---|---|---|
| receiver alone, fixed test pattern | 815 | 12,780 | 78 µs |
| + spectrum generator (simulation only) | 452 | 7,090 | + 63 µs |
| + look-back recorder | 218 | 3,430 | + 151 µs |
| receiver + corrections, fixed test pattern | 194 | 3,050 | 328 µs (corrections + 250 µs) |
| receiver + corrections + generator + recorder | 110 | 1,720 | 580 µs |

- **The pieces add up.** 78 + 250 + 63 + 151 = 542 µs per frame, against 580 µs measured for everything together.
- **The corrections cost the most** on this card at 16-frame buckets.
- **With everything on**, one 5060 Ti carries one 100 GbE port, at 110 Gb/s. Without the generator, which a real system does not have, it would carry about 123 Gb/s.

- **At 100 Gb/s with the recorder:** no incomplete frames, no pool drops, and a maximum receiver lag of 3.7 ms.
  - Each bucket is decided 3.7 ms (p50) and 4.2 ms (max) after it is handed over.
  - Per 16-frame bucket, the recorder's GPU work is a 0.63 ms ring copy and a 2.1 ms reduction, about a quarter of the GPU's time.
- **With the receiver's own corrections also on** (dark subtraction, pixel mask, BLR, dynamic column mask), 100 Gb/s still holds with no drops and the same triggers. Decisions then take 7.5 ms (p50) and 8.2 ms (max), because the corrections share the GPU.
- **Where the recorder's time goes.** The reduction reads each frame at about 70 GB/s, a sixth of this card's 448 GB/s. It is not limited by memory: it accumulates in float64 (to match the NumPy reference bit for bit), and a GeForce card runs float64 at 1/64 of the float32 rate.
  - By an operation count, the float64 adds alone take roughly half of the reduction's time.
  - A float32 or integer reduction would be several times faster on this card. On data-centre GPUs, whose float64 runs at half the float32 rate, this cost goes away.

### Larger GPUs

The same receiver code has been measured on a B200 (`../docs/B200_SYNTHETIC_BENCHMARK_RESULTS.md`, 16 September 2026):
- eight synthetic receivers with the full correction chain and 128-frame buckets completed 2,678 Gb/s at the maximum rate;
- paced at 8 × 100 Gb/s, they kept up at 32 % GPU utilization.

The same chain on laguar's 5060 Ti (two receivers, 128-frame buckets) completed 303.6 Gb/s. On this code, the B200 is therefore 8.8 times the 5060 Ti.

**Estimate for one B200 running all eight ports with corrections and the recorder.** Assume the recorder speeds up by the same measured factor of 8.8. Its 151 µs per frame becomes about 17 µs. The receiver and corrections take 24 µs per frame on the B200 (2,678 Gb/s is 42,000 full frames/s).

| B200 case | µs per frame | full frames/s | Tb/s | margin over 8 × 100 Gb/s |
|---|---|---|---|---|
| receiver + corrections (measured) + recorder (scaled) | 41 | 24,400 | 1.55 | 1.9× |
| the 5060 Ti's 16-frame-bucket full chain without the generator (517 µs), scaled by 8.8 | 59 | 17,000 | 1.08 | 1.35× |

- **Both estimates are conservative for the recorder.** Its reduction is limited by float64 on the GeForce card, and the B200 runs float64 at half its float32 rate. Its ring copy is limited by memory bandwidth, and the B200 has 18 times the 5060 Ti's.
- **Memory.** The B200 has 183 GB; the eight-receiver benchmark used 32 GB of it.
  - A 140 GB ring holds 17,800 full frames: 11 s of one 100 Gb/s port, or 1.4 s of all eight.
  - On the 5060 Ti, 8 GB holds 896 frames: 0.57 s of one port.
- **Room for decision models.** On the 5060 Ti, `scripts/model_budget.py` measured 51 TFLOP/s in bf16: a 4.8 M-parameter spectrum transformer runs at about 45,000 frames/s, and a 353 M-parameter (Laya-size) encoder at about 10 ms per decision.
  - The B200's dense bf16 rate is 2.25 PFLOP/s on paper, 44 times what the 5060 Ti measured.
  - Even at half of that, a per-frame spectrum model could run on every frame of all eight ports (12,560 frames/s) with room to spare, and a Laya-size decision would take about 0.5 ms, on the same GPU as the data.

## Trigger menu (step 2)

Step 1 had one kind of trigger: a window's share of the spectrum, watched by a CUSUM. Step 2 turns that into a menu, the way a collider trigger is set up: a list of **quantities** computed from every frame, **rules** that turn a quantity into a fire, and **logic** that combines fires into capture decisions. The quantities and the rules run in GPU kernels beside the acquisition; only the fires come back to the host.

**Status.**
- The menu runs in `stem_daqiri_rx` on laguar's RTX 5060 Ti: the demonstration below at 100 Gb/s, a quiet run of 1.05 M frames at the maximum rate, and cost runs (*In the receiver* below).
- The engine exists three times with the same arithmetic: Python reference, C++ on the host, CUDA. All three agree exactly on every run, and they reproduce the step 1 receiver run `mn_100g`.
- A spectrum-level simulation (`menu_sim.py`) gives the same picture without a GPU, and is the quick way to try a menu.

### Quantities

Every quantity is a ratio of two per-frame features, summed over a sample of m frames: x = Σ numerator / Σ denominator. The features are the step 1 window sums plus an extra feature block (scan bins and template scores) computed by one more kernel.

| kind | what it is | change is given as | transform |
|---|---|---|---|
| `fraction` | window / all counts | relative | x^(2/3) |
| `ratio` | window / another window, or / a named sum such as `zlp` | relative | log x |
| `centroid` | energy-weighted window / window: the mean energy in a window, in eV | absolute (`change_eV`) | none |
| `template` | Σ counts · log(to/from) / all counts inside `range_eV`: a matched filter between two scenes of the model. Scenes listed under `reject` are projected out, so the score does not move when they happen | a `fraction` of the full from → to shift | none |
| `scan` | every bin of `width_eV`, every `step_eV`, over `range_eV`; each bin is a `fraction` with its own tuned CUSUM | relative | x^(2/3) |

- **Why the transform.** Counts are Poisson, so a share of the spectrum is skewed, and step 1's false alarms came out at 1.2 to 2.2 times the budget. A Monte Carlo with known mean and noise shows the size of the effect: untransformed, upward false alarms run at 1.3 to 2.7 times the budget and downward ones at 0.2 to 0.8 times, for 116 down to 10 counts per sample. With x^(2/3) both directions come out at 1.0 to 1.2 times. Ratios use the logarithm.
- **A scan needs no prior knowledge of where the change is.** One budget covers the whole scan: each bin is tuned to the budget times the number of bins.

### Rules

| rule | fires when | set by |
|---|---|---|
| CUSUM | the cumulative sum of the standardized, transformed value crosses h; k and h are derived per direction from the change and the false-alarm budget, as in step 1 | `change`, `direction` (up, down or both) |
| fast | one sample is further than `fast_z` sigmas from the baseline | `fast` |
| level | the smoothed value crosses an absolute level; edge-triggered, with hysteresis (default 4 sigmas of the smoothed value) | `above`, `below` (or `above_rel`, `below_rel`), `smooth_frames` |
| drift | the smoothed value is further than `drift` from the reference, which is the mean over the last learning period. Catches changes too slow for the CUSUM, whose baseline follows them | `drift` (relative) or `drift_abs` |

### Logic

- **`solo: false`**: the statistic never triggers on its own; it only counts in a coincidence or as a veto.
- **Coincidence**: triggers when all its members have fired, each in a given direction, within N frames. The trigger's onset is the earliest member's.
- **Veto**: for N frames after the veto statistic fires, every other fire is dropped. Meant for changes that are real but not interesting, such as a thickness change, which moves every core-loss window at once.
- **Periodic**: an unconditional capture of M frames every N, as a minimum-bias sample.
- **Capture hold-off** (`capture.holdoff_frames`): after a trigger has opened or extended a capture, further triggers for that many frames are recorded but capture nothing more. Without it, the many statistics that see the same change each extended the capture.

Every fire is written to `signals.json` with what became of it: `trigger`, `member`, `veto`, `vetoed` or `quiet`.

### What runs where

- **GPU, per bucket:** the reduction (step 1), `extra_features_kernel` (one thread per frame and feature: scan bins by fractional overlap, template scores by interpolation) and `engine_kernel` (one thread per statistic, stepping through the bucket's frames). The engine's state stays in GPU memory. Each bucket returns a short list of events (fires and tunings); with nothing happening the list is empty.
- **Host:** the logic above and the capture decisions, on those events.
- **One source for the arithmetic.** `cpp/engine_core.h` holds the per-sample step as a function compiled for both host and device. The recorder option `engine` selects `gpu` (default), `host`, or `both`, which lets the GPU decide and counts every event that differs from the host engine (`engine_mismatches` in the report).
- **Limits:** 32 window sums, 4,096 extra features, 8,192 statistics.

### The demonstration menu

`configs/menus/demo.json` watches the Mn L₂,₃ edge in five ways and scans the core-loss range:

| name | kind | what it watches | rules |
|---|---|---|---|
| `mn_l` | fraction | 636–660 eV | CUSUM for 10 %; drift beyond 6 % |
| `mn_jump` | ratio | 636–660 eV over the pre-edge 600–632 eV | CUSUM for 12 % |
| `mn_l3_pos` | centroid | mean energy in 636–646.5 eV (L₃ position) | CUSUM for 0.5 eV; level below 641.1 eV |
| `mn_wl` | ratio | L₃ over L₂ (636–646.5 over 647.5–658 eV) | CUSUM for 14 %; not solo |
| `mn_reduced` | template | baseline → reduced Mn, 630–665 eV, thickness rejected | CUSUM for half the full shift |
| `thickness` | ratio | plasmon 4–60 eV over the zero-loss peak, every frame | CUSUM for 5 %; not solo; veto for 4,096 frames |
| `core` | scan | 400–800 eV in 8 eV bins every 4 eV: 99 bins, 16-frame samples | CUSUM for 20 % |

Plus a coincidence `mn_valence` (L₃ position down and L₃/L₂ up within 1,024 frames), a 16-frame periodic capture every 16,384 frames, and a 2,048-frame hold-off.

`rx_model.py --menu` builds the plan from the menu and prints, for each statistic, its value and noise, the tuned k and h, the predicted delay, and how many sigmas each scene of the model would move it. For example, reduced Mn moves the template by +5.1 sigmas per sample and thickness by 0.00; thickness moves the plasmon ratio by +13.8 sigmas per frame.

### Simulated run

`menu_sim.py` draws Poisson spectra from the model for a list of events, computes the features with the NumPy reference, and runs the engine and the logic. It skips the pixels, so 47,072 frames take 8 s on a laptop. Five events, with a budget of one false alarm in 10⁷ frames (`results/menu_sim/demo/`):

| event | first fire (frames after the change) | what else fired | outcome |
|---|---|---|---|
| Mn L₂,₃ +15 % | `mn_l` at 103 | `mn_jump` at 159; 5 scan bins in 636–660 eV from 207 | captured, 153 frames of look-back before the change |
| O K −25 %, which no named statistic watches | scan bin at 79 | 11 scan bins in 528–576 eV | captured, 177 frames before |
| Mn reduced (L₃ 1.5 eV lower, L₃/L₂ 2.5 → 4.0) | template at 15 | L₃ position at 55, its level at 191, L₃/L₂ at 679, which completes the coincidence; 4 scan bins | captured, 241 frames before |
| 13 % thicker | `thickness` at 0 | `mn_l` and 51 scan bins, all vetoed | no trigger, as intended |
| Mn L₂,₃ ramp to +12 % over 8,000 frames | `mn_l` drift at 5,471 | no CUSUM fired during the ramp | captured, but the capture does not reach back to the ramp's start |

- The returns to baseline are caught the same way (see `summary.md`). No statistic fired away from a change.
- 54 triggers gave 10 captures of 3,399 frames; 44 triggers fell inside a hold-off.
- The C++ engine and the Python reference agree on all 123 fires, 54 triggers and 227 tunings.

![Named statistics over the simulated run](results/menu_sim/demo/fig_menu_timeline.png)

![Scan bins over the simulated run](results/menu_sim/demo/fig_menu_scan.png)

**False alarms** (`results/menu_sim/quiet/`). The same menu on 2,000,000 quiet frames, with the budget lowered to one in 10⁵ frames for the six named statistics together and the same again for the scan:

| | expected | fires | up | down |
|---|---|---|---|---|
| six named statistics | 20 | 26 | 16 | 10 |
| scan, 99 bins | 20 | 17 | 14 | 3 |
| triggers (four solo statistics and the scan) | 33 | 34 | | |

- Triggers are on budget in total. Replaying the same frames at budgets of 3·10⁴, 10⁵ and 3·10⁵ (`rx_menu_calibrate.py`) puts the named statistics at 1.3 times the budget and the scan at 0.85 to 1.14 times.
- The scan's false alarms are still mostly upward (14 of 17). Its bins hold 7 to 186 counts per sample, and the transform does not remove the skew at the low end.

### In the receiver

Changes to the receiver:
- `lookback.engine` (`gpu`, `host`, `both`) and `lookback.dump_extra` in the receiver config.
- Events of the synthetic source take `ramp_frames`, for changes that grow linearly.
- The report gains the statistic list, the fires, `engine_mismatches`, `event_overflows` and per-bucket reduce, trigger and host-engine times.

All runs below are on laguar, GPU 0 (RTX 5060 Ti), on 2026-12-06 (`results/rx/`).

**Step 1 run again, GPU engine against host engine** (`s2_regress/`). The step 1 configuration `mn_100g` with `engine: both`:
- the same four triggers on the same frames, with the same onsets, k and h as in step 1;
- the window sums file is byte-identical to the step 1 run's;
- 0 events differ between the GPU and host engines.

**Demonstration menu at 100 Gb/s** (`menu_100g/`; 30 s, 47,072 frames, no drops, `engine: both`):

| event | first fire (frames after the change) | what else fired | outcome |
|---|---|---|---|
| Mn L₂,₃ +15 % | `mn_l` at 127 | `mn_jump` at 207; 5 scan bins in 636–660 eV from 207 | captured, 129 frames of look-back before the change |
| O K −25 %, which no named statistic watches | scan bin at 95 | 11 scan bins in 528–576 eV | captured, 161 frames before |
| Mn reduced | template at 15 | L₃ position at 55, its level at 191, L₃/L₂ at 575, which completes the coincidence; 3 scan bins | captured, 241 frames before |
| 13 % thicker | `thickness` at 7 | `mn_l` and 58 scan bins, all vetoed | no trigger, as intended |
| Mn L₂,₃ ramp to +12 % over 8,000 frames | `mn_l` drift at 5,759 | `mn_jump` CUSUM at 6,207 | captured, but the capture does not reach back to the ramp's start |

- The returns to baseline are caught the same way (`summary.md`).
- 51 triggers (2 periodic) gave 10 captures of 3,526 frames (27.7 GB written); 41 triggers fell inside a hold-off.
- One fire is outside the 3,000 frames counted for each change: a scan bin, 3,215 frames into the thicker period, vetoed.
- The Python reference, run on the recorded features, gives the same 143 fires, 51 triggers and 247 tunings. The GPU and host engines differ on 0 events.
- Delays are close to the simulation's (103, 79, 15, 0 and 5,471 frames there).
- The thickness ratio is 4 times noisier than the model predicts (4.6 % per frame against 1.1 %): the model counts only Poisson noise, and the zero-loss sum has more. The engine learns the noise from the data, so it still fires 7 and 3 frames after the two thickness steps.

![Named statistics in the receiver run](results/rx/menu_100g/fig_menu_timeline.png)

![Scan bins in the receiver run](results/rx/menu_100g/fig_menu_scan.png)

**Cost** (`menu_100g/`, `menu_cost/`). GPU time per 16-frame bucket at 100 Gb/s:

| | step 1 plan (1 statistic) | menu (105 statistics, 100 extra features) |
|---|---|---|
| reduction | 2.09 ms | 2.11 ms |
| extra features and engine on the GPU | 0.012 ms | 0.133 ms (p99 0.37) |
| of which extra features alone (run with `engine: host`) | | 0.078 ms |
| host engine instead, CPU time | 0.001 ms | 0.015 ms |
| bucket handed over to decided, p50 | 3.75 ms | 3.94 ms |
| GPU utilization | 47 % | 49 % |

- The menu adds 6 % to the recorder's GPU time per bucket, about 8 µs per frame on top of 151.
- **At this size the engine itself does not need the GPU.** 105 statistics cost 0.055 ms per bucket as a kernel and 0.015 ms on one CPU core. The feature kernels are what must sit on the GPU, because the spectra are there. The GPU engine pays off with many more statistics, or when its inputs come from a model that also runs on the GPU.
- **Maximum rate** (15 s runs with the step 1 events): 225.0 and 224.9 Gb/s with the step 1 plan, 223.4 Gb/s with the menu on the GPU engine, 224.5 Gb/s with the host engine. A repeat of the GPU-engine run reached 192.8 Gb/s because the disk fell behind on 25 GB of captures in 15 s (18 staging waits); that limit is the capture path, not the trigger.
- **With the receiver's corrections on** (`menu_cost/menu_100g_corr`): 100 Gb/s holds with no drops, decisions at 8.2 ms p50 (7.5 ms in step 1), GPU utilization 91 % (89 % in step 1).

**False alarms** (`menu_quiet_max/`). 300 s at the maximum rate with no events: 1,053,680 frames at 223.8 Gb/s, `engine: both`, 0 GPU/host differences. The run used a budget of one false alarm in 10⁵ frames; its recorded features were then replayed by the host engine at four budgets:

| budget (frames per false alarm) | expected per group | named statistics: fires (up / down) | ratio | scan: fires (up / down) | ratio |
|---|---|---|---|---|---|
| 10,000 | 105 | 130 (59 / 71) | 1.23 | 103 (60 / 43) | 0.98 |
| 30,000 | 35 | 48 (21 / 27) | 1.37 | 30 (20 / 10) | 0.85 |
| 100,000 | 10.5 | 14 (5 / 9) | 1.33 | 6 (4 / 2) | 0.57 |
| 300,000 | 3.5 | 5 (1 / 4) | 1.42 | 3 (1 / 2) | 0.85 |

- The replay at 10⁵ gives exactly the fires of the run itself (14 and 6).
- The named statistics run at 1.2 to 1.4 times the budget, the same in simulation. Step 1 had 1.2 to 2.2 times on one statistic. The excess is no longer one-sided, so it is not the Poisson skew; it is probably the learned mean and noise (1,024 frames of learning) and Siegmund's approximation.
- The scan holds its budget. Its fires lean upward (60 of 103 at the lowest budget), less than in the simulation.
- A false alarm of the veto statistic costs 4,096 frames of dead time. At a budget of 10⁷ frames that is negligible; at 10⁵ it would be about 1 % of the time.

### Limits of the menu as it stands

- A veto only drops fires for N frames. Statistics moved by the vetoed change still relearn their baseline, as after any fire.
- A drift fire comes long after a slow change began (5,471 frames here), so the look-back does not hold the beginning. Slow changes need the reduced record (kept for every frame), not the raw ring.
- Scan delays depend on the counts in the bin: 86 to 1,901 frames predicted for a 20 % change across the 99 bins. A slow bin can fire after the veto has run out: one fired 3,215 frames into the thicker period, about 890 frames before the 4,096-frame veto ended.
- `rx_model.py` predicts noise from Poisson statistics alone. That was right for the core-loss statistics and 4 times too low for the thickness ratio. The engine learns the real noise, so only the printed predictions are off.
- Templates come from the model's scenes. A measured pair of spectra would serve the same way.
- Heavier decisions (a spectrum model on every frame, or a Laya-size model per decision) would enter as one more feature block or one more rule; nothing here is built for them yet. *Larger GPUs* gives their time budget.

## Measured bursts (LMTO and Chip A)

Everything above used simulated frames with Poisson noise. This section runs the trigger menu over measured DoEELS bursts:

| | LMTO (2026-11-11) | Chip A (2026-11-12) |
|---|---|---|
| bursts | captures 1–10 with beam, capture 0 dark | captures 150–159 with beam, capture 160 dark |
| complete frames | 1,226 (123 per burst; 119 in capture 7) | 1,230 |
| electrons per frame, zero-loss lane | 9 (4 in captures 5–10) | 972 |
| electrons per frame, core-loss columns | 173 | 323 |
| energy per column (provisional) | 0.140 eV | 0.777 eV |

- Each burst file holds 128 frames of 1024 × 3840 samples; frames 5 to 127 are complete, and only the top detector half (512 rows) carries data.
- Frames are 109.227 µs apart (9,155 frames per second), so a burst covers 13 ms.
- The dose is about 100 times below the synthetic model's. Samples are therefore longer here: 16 to 128 frames per sample, 8,192 frames of learning, a hold-off of 4,096 frames.
- In LMTO captures 1–4 the zero-loss peak sits at the edge of the lane. Captures 5–10 are the quiet pool; captures 1–4 serve as a real change (see *A change between bursts*).

### What real frames need

Three corrections come before the reduction. `measured_prep.py` does them on the host; in the receiver they would come before the look-back tap.

1. **JESD204B alignment characters undone.** About 3,670 samples per frame are replaced by the link's alignment character and are restored from their neighbours' rule (`rawlib.restore_jesd` from the raw-burst analysis).
2. **Columns in physical order.** The stored column order is scrambled within each lane read and within the core.
3. **Hot pixels at their pedestal.** 81 pixels (LMTO) and 55 (Chip A) fire far more often than their neighbours, or fire in the dark burst.

The pedestal and noise of each pixel come from the dark burst (noise 2.0 ADU in the lane, 3.9 ADU in the core).

**The lane needs a threshold.** The reduction as built sums every lane pixel. On real frames the lane's baseline moves from frame to frame by far more than the read noise (a 16-column block by about 5,400 ADU, against 350 ADU expected), and the sum is useless:

| lane sum per frame, in electrons | LMTO mean | LMTO noise | Chip A mean | Chip A noise |
|---|---|---|---|---|
| all lane pixels (as built) | 2,749 | 661 | 969 | 646 |
| lane pixels above 10 ADU | 4 | 3 | 972 | 45 |
| Poisson expectation | | 2 | | 31 |

A new reduction option, `zlp_threshold_adu`, sums only lane pixels above the threshold. It is in the NumPy reference, the plan and the CUDA kernel; with the option absent the recorder's output is unchanged (the stage 1 run is reproduced byte for byte).

### Noise against Poisson

Each statistic's noise over the quiet frames, against the prediction `rx_model.py` makes from Poisson statistics alone. The third column is the same ratio if electrons were counted (local maxima) instead of their charge summed; the fourth is how much smaller the counted noise is than the summed noise.

| statistic | frames per sample | measured / Poisson | if counted | counted noise / summed noise |
|---|---|---|---|---|
| **LMTO** | | | | |
| zero-loss position | 16 | 3.97 | 3.97 | 1.00 |
| low-loss fraction (8–60 eV) | 16 | 1.57 | 1.06 | 0.66 |
| thickness ratio | 16 | 1.55 | 1.03 | 0.66 |
| fraction 60–150 eV | 64 | 1.55 | 1.25 | 0.78 |
| tail fraction (150–430 eV) | 64 | 1.63 | 1.04 | 0.64 |
| scan, 36 bins | 128 | 1.45–1.99, median 1.64 | 0.96–1.39, median 1.05 | 0.65 |
| **Chip A** | | | | |
| zero-loss position | 16 | 2.64 | 2.43 | 0.91 |
| thickness ratio | 16 | 1.30 | 1.05 | 0.79 |
| edge fraction (100–160 eV) | 32 | 1.42 | 1.03 | 0.65 |
| edge jump ratio | 64 | 1.42 | 1.02 | 0.64 |
| tail fraction (400–2400 eV) | 64 | 1.89 | 1.28 | 0.82 |
| scan, 43 bins | 128 | 1.46–2.30, median 2.05 | 1.01–1.53, median 1.15 | 0.73 |

- **Count statistics: 1.3 to 2.0 times Poisson.** The excess comes from summing charge: one electron deposits anything from the threshold to several times the mean. Counting removes most of it and cuts the noise by a fifth to a third. Counting is not in the GPU reduction (that waits for the current DAQ code); the counted numbers here come from a host-side pass.
- **Zero-loss position: 2.6 to 4 times Poisson.** The peak moves at 60 Hz, by 0.080 eV (LMTO) and 0.148 eV (Chip A) in amplitude. With that fit removed, the per-frame scatter drops from 0.234 to 0.081 eV and from 0.325 to 0.156 eV.
- **Within a burst, successive frames of the count statistics look independent.** The variance of 16-frame means is 0.6 to 1.6 times what independent frames give, with no trend. For the zero-loss position it is 6.2 to 6.5 times, as the 60 Hz motion predicts.
- **Between bursts,** the count statistics scatter 0.7 to 2.0 times what their noise predicts (thickness is the highest, at 1.5 and 2.0). The zero-loss position scatters 16 to 24 times.
- The engine learns each statistic's real noise, so these ratios change the delays, not the false-alarm rate.

![noise](results/measured/chip_a/fig_noise.png)

### False alarms

A false-alarm test needs millions of quiet frames; the bursts hold about 1,200. Three sequences of 2,000,000 frames stand in, each replayed by the host engine at four budgets:

- **Poisson:** drawn from the mean measured spectrum (the control: what the tuning assumes).
- **Shuffled:** measured frames drawn at random.
- **Motion:** shuffled, with the fitted 60 Hz zero-loss motion put back coherently in time.

Fires as a multiple of the budget, at budgets of 10⁴, 3·10⁴, 10⁵ and 3·10⁵ frames per false alarm:

| group | sequence | LMTO | Chip A |
|---|---|---|---|
| named statistics | Poisson | 0.88, 1.12, 1.38, 1.31 | 0.39, 0.58, 0.94, 1.31 |
| | shuffled | 0.99, 1.14, 1.25, 1.31 | 1.07, 1.57, 1.75, 1.50 |
| | motion | 0.94, 1.11, 1.50, 0.94 | 1.03, 1.41, 1.88, 2.06 |
| scan | Poisson | 1.09, 1.18, 1.10, 1.35 | 1.14, 1.26, 1.15, 0.90 |
| | shuffled | 1.63, 1.81, 1.70, 1.80 | 1.24, 1.36, 1.60, 1.50 |
| | motion | 1.50, 1.36, 1.40, 1.65 | 1.25, 1.12, 1.00, 1.20 |
| zero-loss position | Poisson | no fires | no fires |
| | shuffled | 0.68, 0.97, 0.75, 0.75 | 0.40, 0.52, 0.25, 0.75 |
| | motion | no fires | no fires |

- **Named statistics hold the budget within a factor of two.** LMTO matches its Poisson control. Chip A runs at 1.0 to 2.1 times the budget where its Poisson control runs below (0.4 to 1.3): at Chip A's high counts the tuning formula is conservative, and the real noise uses up that margin and more.
- **The scan runs 1.2 to 1.8 times over on measured frames, and the excess is upward.** On LMTO at the lowest budget, 281 fires were upward and 45 downward. A bin with few counts gets an occasional large charge deposit, which the square-root-like transform does not tame.
- **The zero-loss position does not false-alarm on the 60 Hz motion.** The change it is tuned for (0.3 and 0.5 eV) is more than twice the motion's amplitude. Shuffled frames fire near the budget because shuffling turns the motion into frame-to-frame noise. On Chip A those fires are all upward: the position's distribution is skewed.
- No level, drift or fast rule fired in any quiet sequence.
- Drawing whole bursts in random order was tried and dropped: 6 to 10 distinct bursts cannot produce the rare runs a false alarm is made of (2 fires where 160 were expected).

![false alarms](results/measured/chip_a/fig_false_alarms.png)

### Changes made of real electrons

Each frame's electrons were split at random into 20 equal classes of detector rows. Inside an event, a window gains the electrons of k classes of another measured frame, or loses k of its own, so a ±5k % change is made of real detector charge. Events last 20,000 frames and repeat 8 times; frames are drawn at random from the quiet pool.

| change | caught | first to fire | delay, median frames (start / end) | ms | predicted | captures that reach back to the change |
|---|---|---|---|---|---|---|
| **LMTO**, 1,300,000 frames | | | | | | |
| 8–60 eV +15 % | 16 of 16 | low-loss fraction | 95 / 95 | 10 | 108 | 16 of 16 |
| 8–60 eV −15 % | 16 of 16 | low-loss fraction | 79 / 79 | 9 | 88 | 16 of 16 |
| 250–300 eV +25 % | 16 of 16 | scan | 1,823 / 1,919 | 200 | 1,781–1,792 | 8 of 16 |
| 100–140 eV −25 % | 16 of 16 | scan | 287 / 255 | 30 | 317 | 16 of 16 |
| **Chip A**, 1,620,000 frames | | | | | | |
| 100–160 eV +10 % | 16 of 16 | edge fraction | 95 / 63 | 10 / 7 | 68 | 15 of 16 |
| 100–160 eV −10 % | 16 of 16 | edge fraction | 95 / 63 | 10 / 7 | 62 | 16 of 16 |
| 8–60 eV +10 % | 16 of 16 | thickness ratio | 31 / 31 | 3 | 31 | 16 of 16 |
| 800–1000 eV +25 % | 16 of 16 | scan | 607 / 575 | 65 | 808–815 | 11 of 16 |
| 1500–1700 eV −25 % | 16 of 16 | scan | 1,567 / 1,663 | 175 | 1,583–1,591 | 12 of 16 |

- **Every change point is caught**, by the statistic meant for it, and the delays follow the predictions made from the learned noise.
- **Fires away from a change:** none on LMTO, one on Chip A (a scan bin; the budget of 10⁷ frames allows about 0.3 in that run).
- **Slow detections outrun the look-back.** These runs keep 256 frames before the estimated onset. For the 25 % changes in weak windows, only half to three quarters of the captures reach back to the change; reaching it every time would take up to 5,023 frames (LMTO) and 3,615 frames (Chip A) before the trigger. That is 0.4 to 0.55 s of the full detector, 4 to 6 times the 896-frame ring of the receiver setup.

### A change between bursts

LMTO captures 1–4 differ from captures 5–10: the zero-loss peak is 0.7 eV lower, at the edge of the lane. A run of 420,000 frames switches between the two groups every 20,000 frames.

- The zero-loss position catches every switch, both ways (20 of 20), 15 frames (2 ms) after it. Every capture reaches back to the switch.
- The count statistics follow (342 fires in all), because the fractions shift: captures 1–4 hold 13 % fewer electrons, lost near the zero-loss peak.

### Measured frames through the CUDA recorder

On laguar (GPU 0, RTX 5060 Ti), measured frames were written as the receiver would hand them over (full 1024 × 3840 frames, corrected, bottom half zero) and replayed through `lookback_bench` with the lane threshold on:

| | LMTO | Chip A |
|---|---|---|
| frames | 2,560: 1,536 quiet, 512 from captures 1–4, 512 quiet | 1,536 quiet |
| spectrum values compared with NumPy | 8,355,840, 0 mismatches | 5,013,504, 0 mismatches |
| window sums, largest relative difference | 1.6 × 10⁻¹³ | 8.8 × 10⁻¹⁶ |
| X-ray pixels vetoed (both) | 4,970 | 20,278 |
| triggers (both) | 3: position at frame 1551, thickness 1599, low-loss 1679 (switch at 1536) | none |
| capture | frames 1295–1679, raw frames byte-identical to the source | none |
| GPU time per 16-frame bucket (median) | 2.13 ms | 2.14 ms |

The replay menu is tuned for 25 % changes with 1,024 frames of learning, so that 1,536 quiet frames are enough to arm it.

### What the measured bursts do not show

- **Time correlation beyond 13 ms.** Each burst is 123 frames, and the bursts are seconds apart. Drift, 1/f noise or mains harmonics slower than a burst are not in the shuffled sequences, apart from the 60 Hz motion that was fitted and put back. The burst-to-burst scatter of the thickness ratio (1.5 to 2.0 times expected) suggests something slow is there. Settling this needs one continuous record of at least 10⁵ frames with nothing happening.
- **The bottom detector half.** These bursts carry the top half only.
- **The energy scale** is provisional (set from the zero-loss position and the dispersion of the raw-burst analysis), which matters for naming windows, not for the noise results.
- **The receiver path.** The three corrections ran on the host beforehand. The receiver built on laguar has neither them nor the new kernel yet.
- **One open observation.** LMTO captures 1–4 hold 167 electrons per frame against 192 in captures 5–10: the core columns have 37 fewer and the lane only 13 more. Where the other 25 go is not explained.

## Machines

- **cisneros (first round of runs).**
  - Intel i7-9700K (8 cores), 62 GB RAM.
  - RTX 2070 8 GB (Turing, sm_75) on a PCIe 3.0 x8 link: 6.3 GB/s host to GPU.
  - NVMe sustains 0.69–0.79 GB/s with fdatasync.
  - 1 GbE only.
- **laguar (second round of runs, see *Benchmarks*).**
  - AMD Ryzen 9 9900X (12 cores), 59 GB RAM.
  - 2 × RTX 5060 Ti 16 GB (Blackwell, sm_120), each on a PCIe 5.0 x8 link.
  - Disks: Samsung 990 PRO (system, PCIe 4.0) and 9100 PRO (`/data`, PCIe 5.0). Captures were written to the 9100 PRO.
  - 2 × Realtek RTL8126 5 GbE.
  - The strata LLM server normally holds 15 of each GPU's 16.3 GB. It was stopped for these runs with `strata runtime stop --profile launch-flash-next-iq3s-256k`, and `~/llms/strata/run-flash-next` starts it again.
- **Why not DAQIRI over the 5 GbE ports.**
  - The recorder's input contract is a bucket in GPU memory, and the two replay sources cover both ways DAQIRI delivers one:
    - pinned host memory then a host-to-GPU copy (DAQIRI's `host_pinned` mode);
    - data already in GPU memory (GPUDirect).
  - GeForce cards are reported not to support GPUDirect RDMA, so a GeForce machine would only exercise the first path.
  - 5 Gb/s is 0.6 GB/s, a twentieth of the rates of interest.
  - A second machine is therefore not needed for these tests.

## Fitting it into the receiver

**Where (done, see *Inside the receiver*).**
- The tap sits in `FramePipeline` in `cpp_daqiri/rx/stem_rx_main.cpp`, after the raw burst copy. It acquires a ring slot, copies the slot's raw bucket (`original_input`) into it on the slot's stream, and submits.
- The copy takes 0.63 ms per 16-frame bucket (126 MB) on the 5060 Ti.
- Using the receiver's own slot buffers as the ring would save the copy, but slot reuse would then have to respect capture holds.

**Bucket size.**
- The receiver normally gathers 128-frame buckets (1.0 GB). The receiver runs here use 16-frame buckets (`stem_rx.frames_per_tensor: 16`), because the trigger cannot see a frame before its bucket is complete.
  - At 100 Gb/s a frame waits at most 10 ms for a 16-frame bucket, against 82 ms for 128 frames.
- With 128-frame buckets a ring slot is 1 GB, so the ring is counted in GB. For example, 40 GB of an A6000 is 40 buckets, or 5,120 frames per receiver.

**Eight receivers.**
- Each port gets one bucket in eight, so no receiver sees the frames in order.
- Each receiver would reduce its own buckets and send the projections to one decision process: 11 doubles per frame, a few MB/s for the whole detector.
- The decision process would broadcast capture windows back, and each receiver would hold its own buckets inside them.
- A receiver's ring then covers eight times as many detector frames. The ring must also cover the round trip.
- This exchange is not implemented here; the tap requires exactly one receiver per process.

## Limitations and next steps

1. **Thresholds.**
   - In the offline scenario, the window sizes, k, h and the warm-up were set by hand. The false-alarm rate there is only checked on its 4,096 frames and on looped quiet replays of 384 distinct frames, and the margin is thin: Li K's downward CUSUM reached about 21 of 22 with no event.
   - The receiver runs derive k and h from a set change and a false-alarm budget. On 411,568 quiet frames, the rate came out 1.2 to 2.2 times the budget, because of Poisson skew at 116 counts per sample.
   - Step 2 transforms the statistic instead (x^(2/3) for shares, log for ratios). On 1.05 M quiet receiver frames the excess is then 1.2 to 1.4 times for the named statistics and none for the scan, and no longer one-sided (see *Trigger menu*).
   - On measured LMTO and Chip A frames the noise is 1.3 to 2.0 times Poisson and the false alarms come out at 1.0 to 2.1 times the budget (see *Measured bursts*). Time correlation beyond 123 frames is untested.
2. **Overlapping captures.** A trigger whose look-back reaches into an already closed capture opens a new capture that copies those frames again.
   - This was 166 of 2,787 frames in the scenario, and 18 % in the stress test.
   - Fix: start the new capture after the previous one ends and link the two.
3. **Bucket fill time.** Decision latency is measured from the end of a bucket's fill. A frame also waits for its bucket to fill: 16 frames, 3.5 ms at 9 GB/s.
4. **Slow, weak changes eat into the look-back.** E3 was detected 127 frames after onset, with an onset estimate 16 frames off, so its capture kept 257 frames before the onset instead of about 380. A change that takes longer than the ring's depth to detect would lose its onset.
   - In the receiver's step run, 15 of 42 captures of 7.5 % steps missed the step, because the onset estimate came late and the delay exceeded `pre_frames` (see *Delay against change size*).
   - Changes of half the tuned size or less mostly become the new baseline: the EWMA follows them before the CUSUM fires. 7 of 22 such steps were caught.
   - Next: a larger `pre_frames` where the ring allows it, or a maximum-likelihood change point over the samples before the trigger instead of the CUSUM's last zero. Where small changes matter, the same window can be watched at two tunings (for example 5 % and 10 %), so small changes are caught without slowing the large ones.
5. **Copy-out bandwidth sets the ring size** (see *Sizing*).
   - laguar's PCIe 5.0 x8 link removed the problem for one GPU. With two GPUs in one host copying out at once, the input copies slowed down instead.
   - Next: measure the GPU-to-host path on the IGX, and pace the copy-out at the rate *Sizing* asks for rather than as fast as possible.
   - Writing captures straight from GPU memory to disk (GPUDirect Storage) would keep them out of host memory.
6. **Scope.**
   - The input is simulated. Inside the receiver it is synthetic packets through the real receive path: no NIC, no FPGA packet timing, and a Poisson-only detector model.
   - Measured frames went through the offline recorder only, after the three corrections were applied on the host. The receiver does not yet do them.
   - One receiver and one GPU per process. Not yet run on an IGX, with real packets, or with eight receivers sharing one decision.
7. **Trigger menu.** See *Limits of the menu as it stands*. The named statistics still run at 1.2 to 1.4 times their false-alarm budget.
8. **Measured data.** See *What the measured bursts do not show*. Next: a continuous record of at least 10⁵ frames with nothing happening, counting in the reduction once the DAQ code has it, and a ring sized for the delays at the real dose.

## How to run

On the GPU machine, from this folder (Python needs numpy, h5py, matplotlib):

```bash
R=~/lookback_runs/lmto4096
python3 lookback_py/simulate.py --config configs/small_lmto.json --out $R --workers 8
python3 lookback_py/plan.py --config configs/small_lmto.json --run $R
python3 lookback_py/run_ref.py --run $R --workers 8
make -C cpp ARCH=sm_75            # sm_120 on laguar
cpp/lookback_bench --plan $R/plan --frames-file $R/frames.u16 --source h2d \
    --dump $R/gpu/dump --capture-dir $R/gpu/captures --report $R/gpu/validation.json --label validation
scripts/bench_cisneros.sh $R ~/lookback_runs/bench
python3 lookback_py/evaluate.py --run $R --bench "$HOME/lookback_runs/bench/bench_*.json" --out results
```

The 4,096-frame run takes 8 GB, and the benchmark matrix writes and deletes up to 36 GB of captures.

On laguar, stop the strata server first (see *Machines*). The same steps then run with `make -C cpp ARCH=sm_120` and the laguar matrix, which writes captures to a scratch folder on `/data`:

```bash
CAP_DIR=/data/lookback_tmp bash scripts/bench_laguar.sh $R ~/lookback_runs/bench_laguar
```

```bash
~/lookback_venv/bin/python lookback_py/evaluate.py --run $R --bench "$HOME/lookback_runs/bench_laguar/bench_*.json" --out ~/lookback_runs/results_laguar
```

laguar's system Python has no packages, so the evaluation there uses a uv environment (`uv venv ~/lookback_venv --python 3.12`, then `uv pip install numpy h5py matplotlib pyyaml`).

### Inside the receiver (laguar)

The receiver runs in the `stem_daqiri:synthetic-amd64` image (built from `../Dockerfile.daqiri`). The build needs a checkout of this repository with `third_party/daqiri` at commit 3cce706 (see `../AGENTS.md`). The recorder is compiled in with `-DSTEM_DAQIRI_ENABLE_LOOKBACK=ON`, which the script below passes; the default is OFF.

The runs recorded under `results/rx/` were made before this folder moved into the repository: the receiver sources were a patched copy in `~/lookback_rx/rx` and this folder was `~/lookback`. The paths in those run records refer to that layout.

```bash
scripts/build_rx_lookback.sh ~/lookback_rx/build     # CUDA_ARCH=120 (5060 Ti); 100 for B200
```

```bash
~/lookback_venv/bin/python lookback_py/rx_model.py --config configs/rx_lmto.json --out ~/lookback_rx/model_mn
```

```bash
GPU=0 scripts/run_rx_lookback.sh configs/rx/rx_lookback_100g.yaml ~/lookback_rx/model_mn ~/lookback_rx/runs/mn_100g /data/lookback_rx/caps_mn_100g
```

```bash
~/lookback_venv/bin/python lookback_py/rx_evaluate.py --run ~/lookback_rx/runs/mn_100g --model ~/lookback_rx/model_mn --captures /data/lookback_rx/caps_mn_100g --out ~/lookback_rx/eval/mn_100g
```

- **Other windows:** `rx_model.py --watch NAME:LO_eV:HI_eV[:CHANGE[:FRAMES_PER_SAMPLE]]`, repeatable. For example, `--watch mn_l:636:660 --watch o_k:532:575` gave the two-window run.
- **Other rates and events:** `scripts/rx_variant.py BASE.yaml OUT.yaml key=value ...`. For example, `synthetic.rate_mode=maximum`, `lookback.enabled=false`, `lookback.capture_dir=""` (captures copied to host memory but not written), or a new `synthetic.spectrum.events` list.
- **False-alarm calibration:** `rx_calibrate.py --run RUN_DIR --model MODEL_DIR --out OUT_DIR [--budgets 1e3,3e3,...]` replays a quiet run's dumped projections at several budgets.
- **Delay against change size:** run `rx_evaluate.py` on a run with repeated steps, then `rx_delays.py --eval EVAL_DIR --model MODEL_DIR`.
- **Each run folder keeps** its config, plan, `daqiri.log`, `lookback_report.json` (+ `.buckets.csv`), `dump/proj.f64` (every frame's window sums) and `nvidia_smi.csv`.
- **Disk:** captures take 7.9 MB per frame, about 3 GB per trigger with these settings.

### Trigger menu

Without a GPU (any machine with a C++ compiler; Python needs numpy, h5py, matplotlib):

```bash
python3 lookback_py/rx_model.py --config configs/rx_lmto.json --menu configs/menus/demo.json --out ~/menu/model
```

```bash
make -C cpp engine_test
```

```bash
python3 lookback_py/menu_sim.py --model ~/menu/model --events results/menu_sim/demo/events.json --frames 47072 --out ~/menu/sim --cpp cpp/engine_test
```

```bash
python3 lookback_py/rx_menu_eval.py --sim ~/menu/sim --events results/menu_sim/demo/events.json --model ~/menu/model --out ~/menu/eval
```

In the receiver (laguar), with the model built by the first command above:

```bash
GPU=0 scripts/run_rx_lookback.sh configs/rx/rx_menu_100g.yaml ~/lookback_rx/model_menu ~/lookback_rx/runs/menu_100g /data/lookback_rx/caps_menu_100g
```

```bash
~/lookback_venv/bin/python lookback_py/rx_menu_eval.py --run ~/lookback_rx/runs/menu_100g --model ~/lookback_rx/model_menu --out ~/lookback_rx/eval/menu_100g
```

- **A menu** is a JSON file with `watch`, `scan`, `coincidence`, `veto`, `periodic` and `capture` entries; `configs/menus/demo.json` has one of each.
- **One receiver run against another:** `rx_compare.py REFERENCE_RUN RUN [OUT.json]` compares counters, triggers, signals, tunings, capture windows and the per-frame dumps of two run directories (used for `results/rx/merge_check`).
- **Engine check on recorded features:** `cpp/engine_test PLAN_DIR FEATURES.f64 OUT.json`, then `engine_check.py --plan PLAN_DIR --features FEATURES.f64 --cpp OUT.json`.
- **False alarms against the budget:** `rx_menu_calibrate.py --run QUIET_RUN --engine-test cpp/engine_test --out OUT_DIR [--budgets 1e4,3e4,...]`, on a run without events made with `lookback.dump_extra: true`. `rx_model.py --false-alarm-frames N` builds a plan at another budget.
- `run_rx_lookback.sh` empties the capture folder it is given before the run.

### Measured bursts

On any machine with the raw bursts (Python needs numpy, scipy, h5py, matplotlib; `measured.raw_dir` and `measured.rawlib_dir` in the config point at the bursts and at the raw-burst analysis code):

```bash
python3 lookback_py/measured_prep.py --config configs/measured_lmto.json --out data/measured/lmto
```

```bash
make -C cpp engine_test
```

```bash
python3 lookback_py/measured_study.py --config configs/measured_lmto.json --data data/measured/lmto --menu configs/menus/measured_lmto.json --out results/measured/lmto --engine-test cpp/engine_test
```

- Chip A: the same with `chip_a` in place of `lmto`.
- `measured_prep.py --stage frames|hot|reduce|count` runs one stage; `measured_study.py --steps noise,quiet,inject,switch` runs some steps and keeps the others' results, and `--steps none` only redraws the figures.
- Preparation takes about 5 GB per data set (`work/` holds the corrected frames and can be deleted afterwards unless a GPU replay is wanted).

GPU replay (plan where the study ran, frames and recorder on the GPU machine, which needs `data/measured/lmto/work` and `pedestal.f32`):

```bash
python3 lookback_py/measured_replay.py plan --config configs/measured_lmto.json --data data/measured/lmto --menu configs/menus/measured_replay.json --out RUN --segments quiet:1536,switch:512,quiet:512
```

```bash
python3 lookback_py/measured_replay.py frames --data data/measured/lmto --out RUN
```

```bash
python3 lookback_py/run_ref.py --run RUN && cpp/lookback_bench --plan RUN/plan --frames-file RUN/frames.u16 --dump GPU/dump --capture-dir GPU/captures --engine both --report GPU/report.json
```

```bash
python3 lookback_py/measured_replay.py check --run RUN --gpu GPU
```
