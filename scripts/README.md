# Python Script Layout

The reusable processing math lives in `stem_analysis/`. Scripts here are entry
points built on top of that package or focused diagnostics from the detector
studies.

## Main Offline Pipeline

Use the top-level compatibility wrapper from the repository root:

```bash
python run_offline_pipeline.py raw_frames.h5 processed_frames.h5 --input-dataset /frames
```

The implementation is `scripts/offline/run_offline_pipeline.py`. It is the
canonical CPU/NumPy reproduction of the `PyTorchProcessorOp` correction chain.

## Directory Roles

- `conversion/`: raw data conversion tools, especially DM4 to uncompressed HDF5.
- `counting/`: thresholds, start/stop control, and conversion to stempy files
  for the electron counting built into `stem_daqiri_rx`.
- `dark/`: dark-frame creation and dark-frame quality-control plotting.
- `offline/`: HDF5 replay-style processing and processed-frame plotting.
- `studies/`: manifest-driven studies that combine multiple files/currents and
  write publication-style summary products.
  `run_nio_threshold_study.py` sweeps ImageJ-style positive thresholds before
  column-spectrum accumulation.
  `run_nio_counting_study.py` applies the full correction chain, calibrates a
  STEMPy standard electron-counting threshold against processed dark frames,
  identifies the sparse counting-valid spectral region from measured event
  occupancy, and compares tail fluctuations with the true `1/sqrt(N)` count
  statistic. It requires the optional `stempy` package and is exposed through
  the top-level `run_nio_counting_study.py` compatibility wrapper.
  `run_nio_per_pixel_counting_study.py` calibrates a fixed threshold map from
  each CoreLoss pixel's temporal dark distribution, validates it on held-out
  dark files, and applies the STEMPy Classic strict local-maximum rule with a
  configurable per-pixel sigma cut (4.5 by default).

  For an independent 15 pA calibration/validation split, first build the dark
  reference from files 1--3 only, then reserve file 4 for false-count testing:

  ```bash
  python make_dark_frame_from_dm4.py \
    "NiO 15pA Dark 0001.dm4" "NiO 15pA Dark 0002.dm4" \
    "NiO 15pA Dark 0003.dm4" \
    --output dark_frame_files_1_3.h5 --output-dir dark_calibration

  python run_nio_per_pixel_counting_study.py \
    --study-root /path/to/studies \
    --output-dir /path/to/per_pixel_counting \
    --dark-frame-path dark_frame_files_1_3.h5 \
    --current-key 0015pA --sigma-multiplier 4.5
  ```

  STEMPy Classic accepts only a scalar background threshold. The per-pixel
  runner therefore reproduces its strict eight-neighbor local-maximum rule in
  NumPy while comparing each candidate against `mean[p] + k * sigma[p]` in
  corrected detector units. Treat the held-out-dark false-count rate as a
  required acceptance metric rather than choosing `k` from spectrum appearance.
  `apply_dead_adc_spectrum_correction.py` reconstructs the known dead top-half
  ADC block at columns 2272..2287 after row aggregation, using a calibrated
  bottom-half spectral contribution and preserving reconstruction uncertainty.
  `analyze_tail_noise.py` compares corrected and thresholded tail fluctuations
  with counting-statistics expectations across the beam-current study.
- `diagnostics/`: narrower scripts used to investigate BLR artifacts,
  dark-frame recovery trends, single-frame samples, or local sanity checks.
  `plot_raw_frame_qc.py` writes per-frame TIFF figures that combine a raw 2D
  frame view with ZLP/CoreLoss BLR-row baseline diagnostics.
  `plot_nio_counted_frame_qc.py` verifies representative STEMPy-counted EELS
  frames against the saved frame/channel matrix and writes corrected-frame,
  event-density, per-frame-spectrum, zoomed event-overlay, and lossless binary
  event-mask views.
  `plot_nio_counted_poisson_band.py` overlays the counted tail with a local
  smooth expectation and its `mu +/- sqrt(mu)` (equivalently relative
  `1 +/- 1/sqrt(mu)`) band. This is a visual complement to, not a replacement
  for, the independent batch-fluctuation test.
  `plot_nio_counted_full_analog.py` compares the complete final analog spectrum,
  including its folded ZLP, with the counting-valid CoreLoss-only STEMPy result.
  `plot_per_pixel_dark_threshold_examples.py` plots representative temporal
  dark distributions, fitted Gaussian models, fixed per-pixel thresholds, and
  independently held-out dark samples, including false-count-prone pixels.
  `analyze_coreloss_features.py` localizes persistent CoreLoss structures such
  as the dead ADC block and separates detector artifacts from repeatable spectral
  features across files and beam currents.

## Invocation

Most scripts also have top-level wrappers for backwards-compatible commands such
as `python make_dark_frame.py ...` or `python compare_nio_stitch_study.py ...`.
When importing from Python, prefer the package/module paths:

```python
from stem_analysis import ProcessorConfig, process_tensor_block
```

Generated HDF5 files, CSVs, figures, Nsight profiles, and local scratch outputs
are intentionally ignored by the repository `.gitignore`.
