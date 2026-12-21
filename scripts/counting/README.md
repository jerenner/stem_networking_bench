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
  select: all               # or clusters, pristine (see "Which electrons")
  # cluster_low: 13.0       # pixels above this belong to a cluster; default: same as low
  # pristine_max_size: 6    # pixels
  # pristine_max_length: 0.75   # rms length in pixels
  centroid: false           # store the 3x3 centre of gravity of every hit
  cluster: false            # store charge and shape of every hit's cluster
  patch: 0                  # 3, 5 or 7: store the image patch around every hit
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

GPU memory per receiver: `buffers_per_receiver * max_events_per_frame * frames_per_tensor` times the
bytes per hit of the start-up settings (4 for the pixel alone, see "More than the pixel"), plus two bits
per pixel of a bucket. With patches, lower `max_events_per_frame`. The buffers keep their size: storing
more per hit at run time leaves room for fewer hits (`counting_control.py status` shows how many).

With `control.enabled: true`, a running receiver is operated with

```bash
python scripts/counting/counting_control.py start low=22 high=400
python scripts/counting/counting_control.py status
python scripts/counting/counting_control.py stop
```

(control socket: `{"command": "set_runtime", "counting": {"action": "start", "low": 22}}`; the state is
under `counting` in every reply).

## Which electrons

A hit's **cluster** is the set of pixels above `cluster_low` that are connected to it, sides or corners,
within the 7 x 7 pixels around it.

| `select` | Stored |
|---|---|
| `all` (default) | every hit, as stempy does. An electron that leaves a track can give several hits |
| `clusters` | one hit per cluster, the largest. Clusters containing a pixel `>= high` are dropped |
| `pristine` | `clusters`, and only if the cluster holds no other hit, has at most `pristine_max_size` pixels and an rms length of at most `pristine_max_length` |

`select` also works with `format: stempy`. To keep the choice open, record `select: all` with
`cluster: true` and select when converting (`counted_to_stempy.py --select pristine`).

In 128 frames of a DIFF burst of 11 December 2026 (low 22, high 400), `clusters` kept 97 % of the
1,580 hits per frame and `pristine` 94 %. The rejected ones carry about six times the charge of a
pristine electron.

`pristine` also rejects electrons that merely landed next to each other, so it loses more where the
image is brighter. Frames added on top of each other to imitate a higher dose:

| Hits per pixel and frame | 0.36 % | 0.73 % | 1.5 % |
|---|---|---|---|
| kept by `pristine` | 93 % | 91 % | 88 % |

1.5 % is roughly 100 pA spread evenly over a 1024 x 960 frame, if a frame takes 27 us (assumed, not
recorded). Do not compare the intensities of bright
and dark regions in `pristine` data without correcting for this.

## More than the pixel

Extra datasets in `format: events`, one row per entry of `/counted/events`:

| Option | Dataset | Bytes per hit | Content |
|---|---|---|---|
| (always) | `events` | 4 | pixel |
| `centroid: true` | `centroid` `int8 [n, 2]` | 2 | row and column offset of the 3 x 3 centre of gravity from the pixel centre, in 1/128 pixel |
| `cluster: true` | `cluster` (compound) | 12 | `charge` (sum), `peak`, `size` (pixels), `hits` (in this cluster), `length` and `width` (rms along and across the longest axis, in 0.02 pixel), `flags` (1: largest hit of its cluster, 2: reaches the edge of the 7 x 7 window) |
| `patch: 3`, `5`, `7` | `patch` `int16 [n, 3, 3]` ... | 18, 50, 98 | corrected pixel values around the hit, rounded; -32768 outside the image |

```python
import h5py
with h5py.File("stem_counted_0.h5") as f:
    c = f["counted"]
    row, column = divmod(c["events"][:], c.attrs["frame_width"])
    row = row + c["centroid"][:, 0] / 128          # position in pixels, pixel centres at whole numbers
    column = column + c["centroid"][:, 1] / 128
    compact = c["cluster"]["length"] * 0.02 < 0.5
```

All of them need dark-subtracted frames. `patch` is the "DST" of the data: hits can be searched again
offline with other rules, but nothing that was below `low` can be recovered, and neighbouring hits store
their shared pixels twice.

What this means for the disk, at one hit per electron (1 pA = 6.24 million electrons per second):

| Stored | Bytes per hit | 100 pA, whole detector | One disk at 4.5 GB/s lasts up to |
|---|---|---|---|
| pixel | 4 | 2.5 GB/s | 180 pA |
| + centroid | 6 | 3.7 GB/s | 120 pA |
| + centroid + cluster | 18 | 11 GB/s | 40 pA |
| 3 x 3 patch | 22 | 14 GB/s | 33 pA |
| 5 x 5 patch | 54 | 34 GB/s | 13 pA |
| 7 x 7 patch | 102 | 64 GB/s | 7 pA |

Several hosts share the load. For longer bursts at high current use `host_buffer_mb`.

**The centroid is not evenly distributed.** The charge of one electron mostly stays in one pixel (on
average 87 ADU in the hit pixel, 13 in each side neighbour, 4 in each corner), so the centre of gravity is
pulled towards the pixel centre: 78 % of the hits of the DIFF burst lie in the middle half of the pixel
instead of 50 %. Drawn on a finer grid as it is, that prints the pixel grid into the image.
`counted_to_stempy.py --upsample 2` stretches the offsets to an even distribution before it writes a
stempy file with 2 x 2 finer pixels. This assumes that on average electrons land anywhere in a pixel
equally often. How much resolution is gained has not been measured; it needs a sharp edge or a known
lattice.

## Files

**`format: events`** (schema `stem.counted.v1`), any length, all receivers of the process in one file:

| Dataset | Type | |
|---|---|---|
| `/counted/events` | `uint32` | all hits, one frame after the other |
| `/counted/frame_number` | `uint64` | detector frame number; not sorted if there are several receivers |
| `/counted/event_start`, `event_count` | `uint64`, `uint32` | where the hits of this frame are |
| `/counted/frame_flags` | `uint8` | 1: packets of its bucket were missing; 2: more hits than fit, none stored |
| `/counted/centroid`, `cluster`, `patch` | | optional, see "More than the pixel" |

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
with NumPy and, if installed, with stempy. It does not test GPU speed or the nvcc build; for those
see the next section.

```bash
HDF5_ROOT=/opt/homebrew python cpp_daqiri/tests/test_counting.py
```

Under NumPy 2, `stempy.image.electron_count` of the stempy 3.4.2 wheel returns event lists in which every
entry is the first event (arrays with stride 0). Files loaded with `load_electron_counts` are not affected.

The centroid, cluster, patch and selection kernels are compared with a plain Python version.

## Measured on a GPU

One RTX 5060 Ti (16 GB), 19 Dec 2026, in the `stem_daqiri:synthetic-amd64` image (CUDA 13, sm_120).

**Same result as the CPU build.** HDF5 replay of 128 frames of a measured DIFF burst (1024 x 960)
gives files identical to the CPU build, dataset by dataset: `events` format (232,484 hits), `stempy`
format, and with BLR and 32 excluded edge rows (205,023 hits).

**Speed.** Synthetic packet source with single-pixel electrons at a flat rate
(`payload_pattern: spectrum`), 1024 x 3840 frames, 16 frames per bucket, generator on the same GPU,
recording to an NVMe disk. "Full" corrections are dark, valid-pixel mask, BLR and the dynamic
half-column mask.

| Corrections | Counting | Hits per frame | Maximum rate |
|---|---|---|---|
| full | off | - | 163 Gb/s |
| full | `local_max` | 6,400 | 131 Gb/s |
| full | `local_max` | 63,000 | 135 Gb/s |
| full | `local_max` | 262,000 | 114 Gb/s |
| dark only | off | - | 254 Gb/s |
| dark only | `local_max` | 6,400 | 184 Gb/s |
| dark only | `threshold` | 6,400 | 217 Gb/s |

- Counting adds about 1.5 ms per 63 million pixels (`local_max`) or 0.7 ms (`threshold`).
- 128-frame buckets (503 million pixels, the size of a 512-frame DIFF bucket) give the same rates.
- At a paced 100 Gb/s with full corrections and counting nothing was lost; the GPU was 74 % busy
  (59 % without counting). Files in `events` and `stempy` format have the same size.
- Hits per frame scale with the frame area: 6,400 per 1024 x 3840 frame is the density of
  1,600 per 1024 x 960 DIFF frame.

**Centroid, clusters, patches, selection** (21 Dec 2026, same GPU and source, full corrections, 6 s runs).
On the measured DIFF burst the GPU files are identical to the CPU build in every value: all hits with
7 x 7 patches, `clusters` with 5 x 5, `pristine` with 3 x 3, and `pristine` in stempy format.

| Stored | Hits per frame | Maximum rate |
|---|---|---|
| pixel | 6,400 | 131 Gb/s |
| pixel, `select: pristine` | 6,400 | 128 Gb/s |
| + centroid | 6,400 | 129 Gb/s |
| + cluster | 6,400 | 129 Gb/s |
| + 3 x 3 patch | 6,400 | 129 Gb/s |
| + 7 x 7 patch | 6,400 | 124 Gb/s |
| `pristine` + centroid + cluster + 5 x 5 patch | 6,400 | 123 Gb/s |
| pixel | 63,000 | 135 Gb/s |
| `pristine` + centroid + cluster | 63,000 | 118 Gb/s |
| the same with `clusters` and `cluster_low` at the noise level (large clusters) | 63,000 | 110 Gb/s |

- At a paced 100 Gb/s nothing was lost with `pristine` + centroid + cluster + 7 x 7 patch at 6,400 hits
  per frame, nor with `pristine` + centroid + cluster at 63,000.
- The synthetic electrons sit in single pixels. Real clusters are larger (1.7 pixels on average), so real
  data should fall between the last two rows.
- 5 x 5 patches at 63,000 hits per frame are about 7 GB/s, more than the disk takes: 321 of 749 buckets
  were dropped and reported.

**Disk and buffers.** The writer reached 4.6 GB/s on that disk (Samsung 9100 PRO) with one receiver.

- 5.1 GB/s of hits for 12 s with `host_buffer_mb: 24000`: nothing lost; the file was complete 4.6 s
  after the run.
- The same for 20 s with `host_buffer_mb: 4096`: 153 of 3,665 buckets dropped once the buffer was
  full. The file is valid and says which frames are missing (`buckets_dropped`, gaps in
  `frame_number`).
- Above about 4 GB/s of hits per receiver, the default `buffers_per_receiver: 4` loses an occasional
  bucket (1 to 7 in 1,100) because the copy off the GPU falls behind for a moment; 16 lost none.
  Such rates mean more than 10 % of the pixels are hit, far beyond where counting is useful.

Not measured: a real NIC, several receivers on one GPU, the site's GPUs, and DIFF-mode frames from
the live source (this branch has no detector-mode support).
