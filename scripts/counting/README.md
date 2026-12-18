# Electron counting and counted HDF5 files (4D-STEM)

`stem_daqiri_rx` can count electrons in every frame on the GPU and save only the hits: a list of
pixel indices per frame instead of the image. This is **off by default**; no config in
`cpp_daqiri/configs/` enables it.

## What it does

The frames that are counted are those of the `corrected` stage (dark, baseline and masks, as far as
they are enabled). With all corrections off the raw samples are counted.

| `method` | Rule |
|---|---|
| `local_max` (default) | stempy's: values `<= low` or `>= high` become 0, then a pixel is a hit if it is strictly larger than all 8 neighbours |
| `threshold` | every pixel with `low < value < high`; one electron that spreads over 3 pixels gives 3 hits |

Hits are stored as `row * width + column` (`uint32`), ascending within a frame, as in stempy.

Recording is started and stopped while the receiver runs. The GPU does no counting in between. If the
disk is too slow, hits wait in host memory (`host_buffer_mb`); when that is full, whole buckets are left
out of the file and reported as dropped. The receiver itself never waits.

## Configuration

Example: [`example_replay.yaml`](example_replay.yaml).

```yaml
counting:
  enabled: true             # allocates the buffers at start-up; default false
  start_recording: false    # true: record from the first bucket
  method: local_max
  low: 22.0                 # in units of the corrected frame (ADU)
  high: 400.0               # 0 = no upper threshold
  # zlp_low / zlp_high      # other thresholds for columns < processor.blr_zlp_width (EELS)
  excluded_edge_rows: 32    # detector reference rows at the top and bottom
  format: events            # or stempy
  filepath_template: "/data/stem_counted_{capture}.h5"   # also {first_frame}
  max_frames: 0             # stop after this many detector frames; 0 = until stopped
  scan_shape: []            # [rows, columns]; required for format: stempy
  frames_per_position: 1
  # Sizes, fixed at start-up:
  max_events_per_frame: 65536   # average over a bucket
  buffers_per_receiver: 4
  host_buffer_mb: 4096
```

GPU memory per receiver: `buffers_per_receiver * max_events_per_frame * frames_per_tensor * 4` bytes,
plus one bit per pixel of a bucket.

With `control.enabled: true`, a running receiver is operated with

```bash
python scripts/counting/counting_control.py start low=22 high=400
python scripts/counting/counting_control.py status
python scripts/counting/counting_control.py stop
```

(control socket: `{"command": "set_runtime", "counting": {"action": "start", "low": 22}}`; the state is
under `counting` in every reply).

## Files

**`format: events`** (schema `stem.counted.v1`), any length, all receivers of the process in one file:

| Dataset | Type | |
|---|---|---|
| `/counted/events` | `uint32` | all hits, one frame after the other |
| `/counted/frame_number` | `uint64` | detector frame number; not sorted if there are several receivers |
| `/counted/event_start`, `event_count` | `uint64`, `uint32` | where the hits of this frame are |
| `/counted/frame_flags` | `uint8` | 1: packets of its bucket were missing; 2: more hits than fit, none stored |

Attributes of `/counted` hold the method, thresholds, frame shape, sensor remap, corrections and totals.

**`format: stempy`**: the objects, types and attributes `stempy.io.SparseArray.write_to_hdf5` writes
(version 3), plus a group `/metadata/stem_daqiri`. Open it with `stempy.io.load_electron_counts`. The
scan starts at the first recorded frame, position = `(frame - first) // frames_per_position`, and
frames that were not received are empty lists.

With several hosts, each one has only its own frames. Record `events` on all of them and merge:

```bash
python scripts/counting/counted_to_stempy.py host0.h5 host1.h5 --scan-shape 512 512 -o scan.h5
```

The receiver does not know where the scan starts. Unless the recording starts with the scan, pass
`--first-frame` (the detector frame number of the first scan position).

## Choosing the thresholds

```bash
python scripts/counting/counting_thresholds.py corrected_burst.h5 --exclude-edge-rows 32 --spectrum
```

uses stempy's formula (noise peak + 4 sigma, mean + 10 sigma) on a burst saved with
`processing_stage: corrected`. Two things seen on the DIFF bursts of 11 December 2026:

- The formula's upper threshold (87) lies inside the electron signal: 28 % of the hits are higher. Those
  are lost or move to a neighbouring pixel, and the number of hits drops by 12 %. With 400 it drops by
  less than 0.1 %.
- The dark frame has to be recent. Without beam and with `low: 22`, a dark frame from the same burst
  gives 10 false hits per frame, one taken 26 bursts later gives 735.

## Tests

`cpp_daqiri/tests/test_counting.py` runs the real kernels and file writer on the CPU and compares them
with NumPy and, if installed, with stempy. It does not test GPU speed or the nvcc build.

```bash
HDF5_ROOT=/opt/homebrew python cpp_daqiri/tests/test_counting.py
```

Under NumPy 2, `stempy.image.electron_count` of the stempy 3.4.2 wheel returns event lists in which every
entry is the first event (arrays with stride 0). Files loaded with `load_electron_counts` are not affected.
