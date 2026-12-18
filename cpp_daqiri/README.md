# stem_daqiri

daqiri-based STEM networking pipeline for `stem_networking_bench`.

The code supports four topologies from one TX/RX implementation:

1. RX-only production integration on IGX Orin + RTX 6000 Ada, fed by an FPGA.
2. Single-box IGX hardware loopback, TX port cabled to RX port.
3. Two DGX Spark nodes connected back-to-back.
4. One through eight GPU-resident synthetic packet sources for processor
   capacity tests without NIC hardware.

The legacy STEM wire format is shared with the Holoscan implementation in
`../cpp/`: one 7786 B packet carries one 3840-sample row payload. The tiled
path also supports the proposed native 8298 B packet with 4096 samples and 960
tiles per frame.

## Build

Populate the pinned daqiri submodule before building:

```bash
git submodule update --init --recursive third_party/daqiri
git -C third_party/daqiri rev-parse --short HEAD
```

The expected pin after the current update is `3cce706`. If `.git/config` is a
read-only bind mount, use a direct clone instead of `git submodule update`:

```bash
rmdir third_party/daqiri 2>/dev/null || true
git clone --recursive https://github.com/NVIDIA/daqiri.git third_party/daqiri
git -C third_party/daqiri checkout 3cce706f5caf1a97351aeaf459fffb4a39478922
git -C third_party/daqiri submodule update --init --recursive
```

Build the daqiri base image once on the target machine:

```bash
cd third_party/daqiri
IMAGE_TAG=daqiri-torch:local BASE_IMAGE=torch BASE_TARGET=dpdk \
    DAQIRI_ENGINE="dpdk" scripts/build-container.sh
cd ../..
```

`DAQIRI_ENGINE` is the current daqiri build knob for engine backends. Older
documentation used `DAQIRI_MGR`; the STEM CMake wrapper still accepts it as a
compatibility alias, but new builds should use `DAQIRI_ENGINE`.

Build the parity-capable STEM daqiri image with TX, RX, mandatory HDF5
replay/writer/correction-file support, and ZeroMQ output/control support:

```bash
docker build -f Dockerfile.daqiri \
    --build-arg STEM_DAQIRI_BUILD_TX=ON \
    --build-arg STEM_DAQIRI_BUILD_RX=ON \
    --build-arg STEM_DAQIRI_REQUIRE_HDF5=ON \
    --build-arg STEM_DAQIRI_REQUIRE_ZMQ=ON \
    -t stem_daqiri:parity-hdf5 .
```

`STEM_DAQIRI_REQUIRE_HDF5=ON` makes HDF5 replay, writer, and correction-file
support mandatory. For a throughput-only image, omit that build arg and use a
separate local tag such as `stem_daqiri:tx-rx`.

The same RX/TX binaries carry the live-validation and sweep controls via YAML:
`stamp_epoch_us`, `capture_latency`, `gpu_header_extract`, `hds`, the
Holoscan-compatible top-level `processor` block, and the `writer` block.
Legacy `stem_rx.subtract_dark` and `stem_rx.apply_valid_pixel_mask` are still
accepted as deprecated aliases when `processor` is absent.

The processor uses the same fused correction order as the Holoscan `tiling`
path for network `uint16`/decoded `int16` and HDF5 replay
`uint16`/`int16`/`float32` input: optional
dark-aware grouped BLR estimation, fused conversion/dark/BLR correction and
batch mean, combined valid-pixel and two-sided dynamic masking with excluded
edge rows, then optional frame reduction.

## Synthetic packet benchmark

Config: `configs/stem_rx_synthetic.yaml`

Set `source: synthetic` and select `num_receivers: 1` through `8` to bypass
DAQIRI/NIC initialization and feed independent, GPU-resident packet cycles into
the production header extraction, frame assembly, processing, and output path.
Use `rate_mode: limited` to test a requested per-receiver rate without hiding
accumulated schedule lag, or `rate_mode: maximum` to measure capacity. The
default config uses native 8192-byte tile payloads and all eight source IDs per
receiver.

This mode tests application/GPU throughput only. It does not test DPDK, RX CPU
polling, GPUDirect, PCIe ingress, or NIC/GPU topology. See
[`docs/SYNTHETIC_PACKET_BENCHMARK.md`](../docs/SYNTHETIC_PACKET_BENCHMARK.md)
for configuration, metric interpretation, Docker commands, memory behavior,
and host/GPU validation procedures.

## Triggered look-back recorder (optional, off by default)

`stem_daqiri_rx` can keep the most recent raw frames in a ring in GPU memory,
watch the spectrum of every frame for a change, and save the raw frames from
before the change to some time after it. The code, its tests, and the measured
results are in [`../lookback/`](../lookback/README.md).

It is off at two levels, and no config in `configs/` enables it:

- **Build:** the recorder is compiled in only with
  `-DSTEM_DAQIRI_ENABLE_LOOKBACK=ON` (default `OFF`). A receiver built without
  it refuses a config that has `lookback.enabled: true`.
- **Config:** with the recorder compiled in, it runs only when the receiver
  YAML has a `lookback:` block with `enabled: true`. The default is `false`,
  and the frame path then has one null-pointer check and nothing else.

When enabled it needs `uint16` raw samples, exactly one receiver per process,
and `lookback.plan_dir` (written by `lookback/lookback_py/rx_model.py` or
`plan.py`). It taps the raw gathered bucket before the receiver's corrections
and does its own reduction, so none of the processor stages has to be on.
Example configs: `../lookback/configs/rx/*.yaml`. Build and run wrappers:
`../lookback/scripts/build_rx_lookback.sh` and `run_rx_lookback.sh`.

The synthetic source also has a third payload pattern for testing it,
`payload_pattern: spectrum` with a `synthetic.spectrum` block: simulated
detector spectra with scripted changes, written into the packets on the GPU.

## Electron counting and counted files (optional, off by default)

`stem_daqiri_rx` can count electrons in every frame on the GPU (stempy's
local-maximum rule or two thresholds) and write only the hits to HDF5, either
as a flat event list or as a file that stempy opens directly. It needs an HDF5
build and a `counting:` block with `enabled: true`; no config in `configs/` has
one. Without it the frame path has one extra flag check. Configuration, file
formats, and tools are described in
[`../scripts/counting/`](../scripts/counting/README.md).

## RX-Only Production

Config: `configs/stem_rx_igx_production.yaml`

Target: IGX Orin with discrete RTX 6000 Ada dGPU, RX only, real FPGA source.
This is the primary deployment. RX packet buffers are device VRAM:

```yaml
memory_regions:
- kind: "device"
  num_bufs: 262144
  buf_size: 8064

stem_rx:
  gpu_header_extract: true
  total_time_to_recv: -1.0

writer:
  noop: true
```

`stem_rx.frames_per_tensor: 16` is intentional in the IGX production config:
this path is RX-only/noop and tuned for lower latency and bounded in-flight
buffering. It is not comparable to 128-frame reduced-output parity baselines.

Set the production PCIe PF and flow match per box:

- `interfaces[0].address`: FPGA-facing PF.
- `flows[0].match.udp_dst`: FPGA UDP destination port.
- `expected_source_mask`: active FPGA sources.

Core assignment on the verified IGX box:

- RX `master_core: 8`
- RX poll queue `cpu_core: 9`
- isolated cores are `9-11`; keep DPDK pollers there.

Run RX in the project container:

```bash
docker run --rm -it \
    --privileged --network host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /dev/hugepages:/dev/hugepages \
    stem_daqiri:parity-hdf5 \
    /opt/stem_daqiri/bin/stem_daqiri_rx \
    /opt/stem_daqiri/bin/configs/stem_rx_igx_production.yaml
```

The output sink is deliberately nonblocking. `FrameAssembler` gathers into a
pool of assembled GPU buffers; a writer thread receives a lease for a completed
slot. If no slot is free, RX advances the window and increments `sink pool drops`
instead of blocking the DPDK poll loop. `writer.noop: true` is the production
default; the HDF5 writer is only a smoke/debug sink.

### Dual FPGA RX

Config: `configs/stem_rx_igx_fpga_dual.yaml`

This configuration receives independent frame streams on PCI functions
`0005:03:00.0` and `0005:03:00.1`. Each interface owns its own frame assembler;
completed batches join only at the shared GPU processor and output sink. The
four-source test mask (`0x0f`) fills 480 of 960 tiles per frame. Change it to
`0xff` when all eight source IDs are active.

The throughput default is `writer.noop:true`. With `writer.noop:false`, the
single sink thread serializes batches from both receivers into one HDF5 dataset
in arrival order. Receiver identity is not encoded in that dataset, matching
the previous Holoscan shared-writer behavior.

```bash
docker run --rm -it \
    --privileged --network host --ipc=host --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /dev/hugepages:/dev/hugepages \
    -v /tmp:/tmp \
    stem_daqiri:parity-hdf5 \
    /opt/stem_daqiri/bin/stem_daqiri_rx \
    /opt/stem_daqiri/bin/configs/stem_rx_igx_fpga_dual.yaml
```

## IGX HW Loopback

Configs:

- RX: `configs/stem_rx_igx_loopback.yaml`
- TX: `configs/stem_tx_igx_loopback.yaml`

Verified hardware values for the local IGX:

- TX PF: `0005:03:00.0`, MAC `48:b0:2d:f4:04:23`
- RX PF: `0005:03:00.1`, MAC `48:b0:2d:f4:04:24`
- TX poll core: `10`, TX master core: `7`
- RX poll core: `9`, RX master core: `8`
- Hugepages: 3 x 1 GiB boot-reserved
- `buf_size: 8064`
- `kind: "device"` with `stem_rx.gpu_header_extract: true`
- TX uses `update_headers_per_burst: true`, so device-memory header writes run
  through the CUDA kernel.

Connect `0005:03:00.0` directly to `0005:03:00.1`, then run:

```bash
cpp_daqiri/scripts/run_igx_loopback.sh --rate 20 --tx-seconds 10 --rx-seconds 60
```

The loopback RX config defaults to `writer.noop: true` and leaves the optional
dark/mask processor off so this command measures RX/TX throughput without disk
I/O or extra processing on the hot path.

## DAQIRI PCAP Capture

DAQIRI also ships a raw packet capture utility, independent of
`stem_daqiri_rx`. The upstream DAQIRI docs describe
`daqiri_example_pcap_writer` as an RX-first pcap writer: it receives DAQIRI raw
bursts, writes a classic Ethernet `.pcap`, and closes the file so tools such as
`tcpdump -r` or Wireshark can read it. The command shape is:

```bash
daqiri_example_pcap_writer <pcap-yaml> <output.pcap> [--tx]
```

Use `--tx` only for DAQIRI's self-contained demo transmitter. For tcpdump-like
capture from the FPGA or an external sender, omit `--tx`; if the YAML still
contains `bench_tx`, the example prints that the transmitter is disabled.
Remove any unused TX interface placeholders from an RX-only YAML unless they
have been filled with valid values.

In the STEM DAQIRI container, the utility comes from the base DAQIRI install:

```bash
docker run --rm -it \
    --privileged --network host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --mount type=bind,source=/dev/hugepages,target=/dev/hugepages \
    --mount type=bind,source=/tmp,target=/capture \
    --mount type=bind,source="$PWD/cpp_daqiri/configs/pcap_capture.yaml",target=/cfg/pcap_capture.yaml,readonly \
    stem_daqiri:tx-rx \
    timeout --signal=INT --preserve-status 10s \
    /opt/daqiri/bin/daqiri_example_pcap_writer \
        /cfg/pcap_capture.yaml \
        /capture/stem-fpga.pcap
```

The `timeout --signal=INT --preserve-status 10s` wrapper bounds the capture and
lets the example close the pcap cleanly; omit it for an interactive capture
that runs until Ctrl+C. The example mounts host `/tmp` for a short smoke
capture; substitute a fast NVMe-backed directory for longer captures.

Use a pcap-specific DAQIRI YAML, not `stem_rx_*.yaml`; the pcap writer expects
`bench_rx`. Start from DAQIRI's
`third_party/daqiri/examples/daqiri_example_pcap_writer_tx_rx.yaml` or the
installed `/opt/daqiri/bin/daqiri_example_pcap_writer_tx_rx.yaml`, then adapt it
for STEM traffic:

- Set `bench_rx.interface_name` to the RX interface.
- For RX-only capture, remove `bench_tx` and any unused TX-only interface or
  replace all TX placeholders with valid loopback values.
- Set the RX interface PCIe address, queue core, and flow match for the FPGA
  source and UDP port.
- Set the RX memory-region `buf_size` to at least the 7786 B STEM packet size;
  use 8064 to match current STEM configs, or 8192 only after native tile payloads
  are confirmed.
- Mount the output directory into the container. A `--rm` container loses an
  unmounted `/tmp` capture when it exits.

The pcap writer is a diagnostic capture path, not the production frame pipeline:
it records raw packets before STEM assembly, does not apply dark/mask processing,
and may be limited by device-to-host copy bandwidth or storage I/O.

To validate the capture path with this repository's STEM TX, run the pcap
writer detached, wait for the RX core, then send a short loopback burst:

```bash
PCAP=/tmp/stem-tx-loopback.pcap
docker rm -f stem_pcap_rx >/dev/null 2>&1 || true

docker run -d --name stem_pcap_rx \
    --privileged --network host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --mount type=bind,source=/dev/hugepages,target=/dev/hugepages \
    --mount type=bind,source=/tmp,target=/capture \
    --mount type=bind,source="$PWD/cpp_daqiri/configs/pcap_capture.yaml",target=/cfg/pcap_capture.yaml,readonly \
    stem_daqiri:tx-rx \
    timeout --signal=INT --preserve-status 20s \
    /opt/daqiri/bin/daqiri_example_pcap_writer \
        /cfg/pcap_capture.yaml \
        "/capture/$(basename "$PCAP")"

for _ in $(seq 1 60); do
    docker logs stem_pcap_rx 2>&1 | grep -q "Starting RX Core" && break
    sleep 1
done

docker run --rm \
    --privileged --network host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    --mount type=bind,source=/dev/hugepages,target=/dev/hugepages \
    --mount type=bind,source="$PWD/cpp_daqiri/configs/stem_tx_igx_loopback.yaml",target=/cfg/stem_tx_igx_loopback.yaml,readonly \
    stem_daqiri:tx-rx \
    /opt/stem_daqiri/bin/stem_daqiri_tx \
        /cfg/stem_tx_igx_loopback.yaml \
        --seconds 0.1 \
        --rate 1

docker wait stem_pcap_rx
tcpdump -nn -r "$PCAP" -c 3 -e -vv
docker rm stem_pcap_rx
```

The captured packets should be Ethernet/IPv4/UDP frames from
`48:b0:2d:f4:04:23` to `48:b0:2d:f4:04:24`, UDP `4096 -> 4096`, with Ethernet
length 7786 and IPv4 length 7772.

For repeatable validation, use the DAQIRI validation script:

```bash
# Deterministic replay/processor/writer suite; does not need live NICs.
cpp_daqiri/scripts/run_daqiri_validation.sh hdf5

# Parser and failure-mode checks; does not need live NICs.
cpp_daqiri/scripts/run_daqiri_validation.sh config

# Live IGX loopback tests against a running stem_daqiri_live container.
cpp_daqiri/scripts/run_daqiri_validation.sh live-smoke  # non-HDS, 1 Gbps
cpp_daqiri/scripts/run_daqiri_validation.sh live-wire   # non-HDS, unbounded TX
cpp_daqiri/scripts/run_daqiri_validation.sh hds-smoke   # HDS, 1 Gbps
cpp_daqiri/scripts/run_daqiri_validation.sh hds-wire    # HDS, unbounded stress
cpp_daqiri/scripts/run_daqiri_validation.sh live-writer # writer.noop:false
cpp_daqiri/scripts/run_daqiri_validation.sh live-pixel  # non-HDS/HDS HDF5 compare
```

Latest local validation after the daqiri pin update to `3cce706`:

- `hdf5`, `config`, and `live-all` passed against `stem_daqiri:parity-hdf5`.
- Non-HDS unbounded 30-minute soak passed: 1800 s TX, 22.4 TB sent,
  99.632 Gbps TX, 2,811,664 frames assembled, zero DPDK missed, error, or
  out-of-buffer counters, and zero sink drops/errors.
- HDS has passed the scripted short stress gate. A long HDS soak and a fresh
  Holoscan end-to-end comparison are still separate follow-up tests.

If you prefer a long-running container for manual `docker exec` testing,
launch it from the repo root:

```bash
docker rm -f stem_daqiri_live >/dev/null 2>&1 || true

docker run -d --name stem_daqiri_live \
    --privileged --network host --ipc=host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /dev/hugepages:/dev/hugepages \
    -v /tmp:/tmp \
    -v "$PWD":/workspace/stem \
    -w /workspace/stem \
    stem_daqiri:parity-hdf5 \
    sleep infinity
```

`docker exec` does not rerun NVIDIA's entrypoint setup, so exec sessions must
prepend CUDA's forward-compat library directory or CUDA calls can fail with
`CUDA driver version is insufficient for CUDA runtime version`:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-}
```

The helper wrapper applies that automatically:

```bash
cpp_daqiri/scripts/daqiri_docker_exec.sh \
    stem_daqiri_hello --self-test
```

For a long non-HDS soak, keep RX alive longer than TX so it can drain and print
the final summary. This reproduces the current 30-minute coverage shape:

```bash
docker exec -d stem_daqiri_live bash -lc \
  'export LD_LIBRARY_PATH=/usr/local/cuda/compat/lib:${LD_LIBRARY_PATH:-};
   rm -f /tmp/stem_daqiri_soak_nonhds.log /tmp/stem_daqiri_soak_nonhds.rc;
   /opt/stem_daqiri/bin/stem_daqiri_rx \
     /opt/stem_daqiri/bin/configs/stem_rx_igx_loopback.yaml \
     --seconds 1860 > /tmp/stem_daqiri_soak_nonhds.log 2>&1;
   echo $? > /tmp/stem_daqiri_soak_nonhds.rc'

cpp_daqiri/scripts/daqiri_docker_exec.sh \
  /opt/stem_daqiri/bin/stem_daqiri_tx \
  /opt/stem_daqiri/bin/configs/stem_tx_igx_loopback.yaml \
  --seconds 1800 --rate 0

cpp_daqiri/scripts/daqiri_docker_exec.sh \
  bash -lc 'cat /tmp/stem_daqiri_soak_nonhds.rc;
            tail -80 /tmp/stem_daqiri_soak_nonhds.log'
```

Manual RX-first launch:

```bash
docker rm -f stem_igx_rx 2>/dev/null || true

docker run -d --name stem_igx_rx \
    --privileged --network host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /dev/hugepages:/dev/hugepages \
    stem_daqiri:parity-hdf5 \
    /opt/stem_daqiri/bin/stem_daqiri_rx \
    /opt/stem_daqiri/bin/configs/stem_rx_igx_loopback.yaml \
    --seconds 60
```

Then TX:

```bash
docker run --rm \
    --privileged --network host \
    --gpus all \
    --ulimit memlock=-1 --ulimit stack=67108864 \
    -v /dev/hugepages:/dev/hugepages \
    stem_daqiri:parity-hdf5 \
    /opt/stem_daqiri/bin/stem_daqiri_tx \
    /opt/stem_daqiri/bin/configs/stem_tx_igx_loopback.yaml \
    --seconds 10 \
    --rate 20
```

### Live FPGA platform profile

Use `scripts/run_igx_fpga_profile.sh` on the IGX host to run the dual-FPGA
receiver and `tegrastats` over the same timed interval. The default duration is
five minutes and the default platform sampling interval is one second:

```bash
cpp_daqiri/scripts/run_igx_fpga_profile.sh \
  --config cpp_daqiri/configs/stem_rx_igx_fpga_dual.yaml \
  --dark /absolute/path/to/walking_dot_dark_frame.h5 \
  --seconds 300 \
  --output-root /absolute/path/to/daqiri_profiles
```

The script creates a unique timestamped directory containing the exact YAML,
its hash and Git commit, timestamped DAQIRI output, raw `tegrastats` output,
a tab-separated platform timeline, and synchronized `nvidia-smi` samples when
the discrete GPU is visible. `tegrastats` captures Orin CPU, memory-controller,
power, temperature, and integrated-GPU data; `nvidia-smi` captures utilization,
memory, clocks, temperature, and power for the RTX GPU used by CUDA. The
script starts both samplers one second before the container to capture a
baseline and records the start times in `run_metadata.txt`. It stops the
samplers and container on normal completion, Ctrl-C, or termination.

The script must run on the IGX host, where `tegrastats`, Docker, the NICs, and
the hugepage mount are available. The dark-frame argument can be omitted only
when the selected YAML does not refer to `/calibration/dark.h5`.

Analyze a completed timestamped profile on a system with Python, pandas, NumPy,
and Matplotlib:

```bash
python cpp_daqiri/scripts/analyze_igx_fpga_profile.py \
  /absolute/path/to/daqiri_profiles/20260726T170603Z
```

The analyzer aligns telemetry to the DAQIRI worker interval and writes an
`analysis` subdirectory containing a keep-up dashboard, synchronized platform
timeline, CPU-core heatmap, Markdown summary, and machine-readable JSON metrics.
The dashboard reports startup NIC-drop events separately from steady-state
pipeline backpressure and labels the compatibility tile discard as intentional.

### Controlled burst acquisition

`burst_writer` captures a configured number of contiguous frame buckets without
turning the continuous HDF5 writer into a source of uncontrolled backpressure:

```yaml
writer:
  noop: true

burst_writer:
  enabled: true
  start_armed: false
  processing_stage: "corrected"
  filepath_template: "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5"
  dataset_name: "/frames"
  buckets_per_capture: 1
  capture_count: 1          # 0 means unlimited
  rearm_after_write: true
  strict_complete: true
  threshold:                # used only for processing_stage: thresholded
    zlp: 0.0
    core_loss: 0.0
```

The `enabled` flag allocates sink-owned GPU and pinned-host buffers at process
startup. `start_armed` chooses the initial state; the control API can arm or
disarm later without allocating memory. With `strict_complete: true`, it
waits for the next complete bucket. It reserves all buffers needed by
`buckets_per_capture`, copies those consecutive buckets into sink-owned GPU
buffers, and writes one HDF5 file. NIC polling, assembly, and GPU processing
continue while the file drains; later buckets are deliberately omitted from
the burst sink and counted as `burst buckets ... skipped busy`. They are not
reported as NIC drops. After writing, the sink rearms unless the capture limit
was reached or `rearm_after_write` is false.

The two HDF5 modes are intentionally mutually exclusive: set `writer.noop` to
true whenever `burst_writer.enabled` is true. For multiple receivers, the
filepath template must include `{receiver}`. Supported substitutions are
`{receiver}`, `{capture}`, `{stage}`, and `{first_frame}`.

**Burst numbering (monotonic, shared):** `{capture}` is one sequence shared by all receivers of the process (rx0 and rx1 get
the same number for a capture started together), persisted in `burst_writer.capture_counter_file` (default
`/data/.stem_burst_counter`, empty = folder scan only) and never reused: a new arm/restart starts at
max(counter file, 1 + highest number already in the target folder). Files are created exclusively (`H5F_ACC_EXCL`); if a name
exists anyway the writer uses `..._dupN.h5` and logs it. Logic lives in `rx/stem_capture_counter.h` (test:
`tests/test_capture_counter.cpp`), so every client of the receiver benefits, not only the GUI.

Supported stages are:

| Stage | Burst dtype | Definition |
|---|---|---|
| `raw` | input dtype | Assembled frames before detector corrections |
| `dark_subtracted` | `float32` | Raw minus the configured dark frame |
| `dark_blr` | `float32` | Dark subtraction plus grouped BLR, before masks |
| `corrected` | `float32` | Dark + BLR + valid-pixel and dynamic masks |
| `thresholded` | `float32` | Corrected analog values above the configured positive regional threshold; all others zero |

`counted` is reserved as a stage name and is rejected here rather than being
silently approximated by thresholding. Counted data has its own output, see
"Electron counting and counted files".

Burst buffers are allocated before DAQIRI starts, avoiding runtime allocation
on the packet path. This is intentionally memory intensive: one 128-frame
1024x3840 bucket uses 960 MiB as `uint16` or 1,920 MiB as `float32`, in both
GPU and pinned host memory, per receiver. Increase `buckets_per_capture` only
after checking the available GPU and host memory.

In the Qt console, **Apply capture settings** changes stage/path/count policy
without starting a capture and is accepted only while the burst sink is idle.
**Apply settings and arm** makes the same update and then waits for the next
eligible bucket sequence. If the state is **NOT ALLOCATED**, enable **Allocate
burst writer** under **Apply on restart** and restart acquisition first; live
controls cannot create the multi-gigabyte startup buffer allocation.

Mount the output directory when running the container:

```bash
-v /absolute/host/burst_output:/data
```

### Thinned ZeroMQ stream

`thinned_stream` publishes display products without retaining or transmitting
the full 128-frame bucket:

```yaml
thinned_stream:
  enabled: true
  start_publishing: true
  endpoint: "tcp://*:5556"
  topic_prefix: "stem"
  total_refresh_hz: 10.0
  processing_stage: "corrected"
  representative_frame_index: 64
  include_representative_frame: true
  include_bucket_sum: true
  queue_depth: 2
  threshold:
    zlp: 0.0
    core_loss: 0.0
```

The refresh rate is global. Receivers are selected round-robin, so two active
receivers at 10 Hz produce approximately 5 messages/s per receiver. A value of
zero publishes every round-robin opportunity and is intended for validation,
not live full-rate operation. The acquisition thread launches one GPU kernel
that extracts the representative frame and accumulates the bucket sum, then
copies only those enabled products to pinned memory. Both are `float32`, even
for raw input, so a 128-frame sum cannot overflow `uint16`.

The publisher has a bounded slot pool and coalesces queued products to the
newest one. A slow or disconnected viewer therefore loses display updates but
cannot backpressure frame assembly. Runtime counters report queued, published,
coalesced, and no-buffer products.

Each publication is a ZeroMQ PUB multipart message:

1. Topic: `stem/rx/<receiver>/<processing_stage>`
2. UTF-8 JSON metadata with schema `stem.thinned.v1`
3. Optional representative `[height,width]` little-endian `float32` bytes
4. Optional bucket-sum `[height,width]` little-endian `float32` bytes

With Docker `--network host`, a remote viewer connects directly to
`tcp://<IGX-management-IP>:5556`. Install `pyzmq` and NumPy on a viewer machine
and inspect the stream with:

```bash
python cpp_daqiri/scripts/inspect_thinned_stream.py \
  --endpoint tcp://192.168.10.42:5556 \
  --topic stem/ \
  --count 10
```

Use `--save-dir PATH` to save metadata and raw float32 arrays for viewer
development. ZeroMQ PUB/SUB is live-only: connect the subscriber before the
desired acquisition if the first products matter.

### Live DAQ control and Qt console

An independent ZeroMQ REP endpoint controls runtime-safe settings and stages
restart-required settings:

```yaml
control:
  enabled: true
  start_acquisition: false
  endpoint: "tcp://*:5557"
  runtime_config_path: "/tmp/stem_daqiri_runtime.yaml"
```

Runtime-safe controls are applied between bucket reservations:

- arm, disarm, or abort controlled burst capture
- change burst filename, dataset, capture count, completeness policy,
  thresholds, and bucket count up to the startup allocation
- enable/disable publication and change its stage, refresh rate, representative
  frame, topic, products, and thresholds

The burst output dtype family is fixed by its startup allocation. Changing
between network raw `uint16`/`int16` and processed `float32`, increasing the maximum
burst size, enabling an unallocated output, changing ZeroMQ endpoints/queue
depth, processor kernels/calibration, continuous writer settings, or receiver
packet/NIC geometry requires restart.

`stem_daqiri_supervisor` is the persistent DAQ service. It owns the public REP
endpoint and launches `stem_daqiri_rx` as a disposable child with a private IPC
control endpoint. Consequently, the GUI remains connected while acquisition is
stopped or restarting. **Stop acquisition** drains RX and releases DPDK, NIC,
GPU, and auxiliary-output resources without exiting the supervisor; **Start
acquisition** launches a fresh child using the last active configuration.

`stage_restart` merges requested values into a complete pending YAML tree.
`restart` validates that tree and atomically writes `runtime_config_path`; only
then does RX drain outputs, shut down DAQIRI, and exit with status 75. The
supervisor waits for complete child termination before launching a new RX child
with the generated configuration. DAQIRI engine-level NIC/queue changes cannot
be preflighted while DPDK owns the interfaces; those are validated by
`daqiri_init` after relaunch and can still cause the new child to stop with its
configuration error while the supervisor remains available for inspection.

For a persistent, remotely controlled container invocation, run the installed
supervisor instead of the RX binary:

```bash
/opt/stem_daqiri/bin/stem_daqiri_supervisor \
  /run/stem_rx.yaml
```

The supervisor rewrites only the child copy of the YAML so RX binds a private
`ipc:///tmp/stem_daqiri_rx_control.ipc` endpoint; `control.endpoint` remains the
public supervisor address. With `control.start_acquisition: false`, only the
supervisor starts; the GUI launches the first RX child. Set it to `true` to
begin acquisition as soon as the service starts. `STEM_DAQIRI_START_STOPPED=1`
overrides either setting and forces an idle launch. An optional `--seconds 120`
limits each RX child to 120 seconds, but the supervisor stays online afterward;
omit it for acquisition that runs until Stop. Running `stem_daqiri_rx` directly
remains valid for noninteractive tests, but GUI Start/Stop requires the
supervisor.

#### Mock instrument control

The dual-FPGA configuration enables the phase-one mock instrument service:

```yaml
instrument:
  enabled: true
  mode: "mock"
  endpoint: "ipc:///tmp/stem_daqiri_instrument.ipc"
  launch_service: true
  service_binary: "/opt/stem_daqiri/bin/stem_daqiri_instrument_mock"
  mock:
    step_duration_ms: 150
    audit_log_path: "/tmp/stem_instrument_mock_audit.jsonl"
    fail_operation: ""
    fail_step: 0
    fail_once: true
```

The supervisor starts this separate process before launching RX and merges its
state into every normal `get_state` response. Camera power, insertion,
detector resynchronization/alignment, and scan start/stop are serialized
asynchronous operations; requests return promptly while progress appears under
`instrument.operation`. The mock changes no camera-head or FPGA hardware.

Only namespaced intent commands are routed: `camera.*`, `detector.*`, `scan.*`,
`instrument.*`, and `operation.*`. `mock.set_failure` is additionally available
in mock mode for deterministic failure-path tests. No raw shell, `dsh`, SSH, or
register-write endpoint is exposed.

After rebuilding the container, validate the process boundary through the
supervisor while acquisition is stopped:

```bash
python /opt/stem_daqiri/bin/validate_mock_instrument.py \
  --endpoint tcp://127.0.0.1:5557
```

The client requires `pyzmq`; it can instead be run from the host checkout at
`cpp_daqiri/scripts/validate_mock_instrument.py` if the runtime image does not
provide the Python binding.

The validation powers up the simulated camera, resynchronizes links, configures
and starts a mock scan, and verifies an injected resync failure. The JSONL audit
log records operation acceptance and final status. See
[`../docs/CAMERA_HEAD_CONTROL_PLAN.md`](../docs/CAMERA_HEAD_CONTROL_PLAN.md) for
the boundary between this mock and future reviewed hardware adapters.

#### Persistent camera/FPGA emulator

`instrument.mode: emulated_readonly` connects the real read-only adapter to
persistent loopback camera-text and FPGA-register responders. The supervisor
launches it automatically and it remains available while acquisition is stopped.
Both Qt and DM use their existing read buttons and control port; results are
explicitly marked **SIMULATED**. This tests the actual camera parsers and FPGA
UDP read protocol without camera credentials or hardware traffic, but does not
test SSH authentication or generate detector images.

After rebuilding the image, run the supervisor with installed config
`/opt/stem_daqiri/bin/configs/stem_instrument_emulated.yaml` (or copy
[`configs/stem_instrument_emulated.yaml`](configs/stem_instrument_emulated.yaml)
to a host-mounted config). The installed `validate_emulated_instrument.py`
client verifies all readbacks and can inject timeout, malformed-response,
suspect-probe, and FPGA-link fault scenarios. See
[`instrument/README.md`](instrument/README.md#persistent-camerafpga-emulation)
for the minimal Docker invocation and validation commands. The original `mock`
mode remains available for simulated power/scan operations; the new emulator
is specifically for exercising the read-only hardware-adapter path.

The optional `instrument.emulator.slow_control.enabled: true` extension exercises
the new big-endian TLBBTC protocol from `slow_control/jesd_regs.py`. Qt adds an
**Input masks / JESD** page; DM adds **Input mask** and **JESD status** sub-tabs
under **Links**. Two independent top/bottom demo boards each have eight input
bits, verified simulated mask writes, status/stall flags, and fault injection.
Sync polarity is explicitly assumed active-high by default. Receiver source/tile
expectations and real FPGA data are unchanged. See
[`instrument/TLBBTC_EMULATOR.md`](instrument/TLBBTC_EMULATOR.md) for setup and
the installed `validate_tlbbtc_emulator.py` test client.

#### Read-only camera and FPGA telemetry

`instrument.mode: hardware_readonly` selects the new live adapter rather than
the mock. It provides the same `camera.read_temperature`, `camera.read_biases`,
and `detector.read_link_status` commands to both the Qt and DigitalMicrograph
controls. Camera reads use the recovered fixed SSH/`dsh` commands; board status
uses the original UDP register-read protocol for register 420. This mode rejects
all power, bias-setting, link-reset/alignment, and scan operations. It never runs
the old server or its initialization routines.

Start with [`configs/stem_instrument_readonly.yaml`](configs/stem_instrument_readonly.yaml),
which keeps acquisition stopped. Reads are explicitly requested, asynchronous,
and timestamped; normal GUI state polls return cached observations and do not
probe the hardware. The service stays in its own process while the supervisor
retains the existing public control endpoint. Rebuild the container to install
the adapter and its SSH/Python dependencies. See
[`instrument/README.md`](instrument/README.md) for the protocol details,
credential mounts, first IGX test, GUI readout tabs, and hardware-free tests.

The PySide6 console combines the SUB viewer with the REP controls:

```bash
python3 -m venv .venv-stem-daq
source .venv-stem-daq/bin/activate
pip install -r cpp_daqiri/gui/requirements.txt
python cpp_daqiri/gui/stem_daq_gui.py \
  --stream-endpoint tcp://127.0.0.1:15556 \
  --control-endpoint tcp://127.0.0.1:15557 \
  --max-render-hz 5
```

`--max-render-hz` limits expensive Qt image redraws without changing the DAQ
publication rate. The viewer retains only the newest received product and only
renders the selected image/profile tab. Changing the publication rate in the
GUI takes effect only after **Apply visualization settings** succeeds through
the control endpoint.

When DigitalMicrograph (or another application) owns the live display, run the
Qt application as a compact controller:

```bash
python cpp_daqiri/gui/stem_daq_gui.py \
  --controls-only \
  --control-endpoint tcp://127.0.0.1:15557
```

Controls-only mode does not create a ZeroMQ SUB socket, receive image payloads,
or run the Qt image renderer. It therefore leaves the thinned data stream to
DigitalMicrograph while retaining all lifecycle, burst, runtime, restart, and
state controls. Only the control port needs to be forwarded for this process;
DigitalMicrograph still needs the data-port forwarding shown below.

For an IGX reached through `qdaq01`, forward both ports from the local
machine:

```bash
ssh -N \
  -L 15556:igx-daq2:5556 \
  -L 15557:igx-daq2:5557 \
  -i ~/.ssh/qdaq01_key user@qdaq01
```

If `qdaq01` cannot resolve or route `igx-daq2`, use the IGX management IP
in both forwarding targets. The DAQ container must use `--network host`.
The REP protocol is intentionally lightweight and has no built-in
authentication; firewall port 5557 to the management network and normally
access it only through an SSH tunnel.

If DATA is online but CONTROL remains offline and SSH reports `connect failed:
Connection refused`, the PUB endpoint is working but nothing is listening on
IGX port 5557. Confirm that the host configuration mounted into the container
contains the `control:` block above, rebuild/restart with the control-capable
image, and check the host-network listener while RX is running:

```bash
sudo ss -ltnp | grep ':5557'
```

The application startup log also reports the enabled control endpoint. The GUI
backs failed status probes off to avoid accumulating SSH forwarding channels.

Develop and test the GUI without CUDA, DAQIRI, or detector hardware by running
the synthetic server and connecting to its default local ports:

```bash
python cpp_daqiri/gui/mock_stem_daq.py
python cpp_daqiri/gui/stem_daq_gui.py \
  --stream-endpoint tcp://127.0.0.1:5556 \
  --control-endpoint tcp://127.0.0.1:5557
```

### DigitalMicrograph prototype

`dm/stem_dm_viewer.py` is a lightweight subscriber for Gatan
DigitalMicrograph's embedded Python environment. It creates persistent DM image
windows for each receiver's representative frame and bucket sum. Its background
loop also services `dm/stem_dm_controls.s`, a modeless native DM palette for
start/stop, visualization settings, phase-one burst controls, and status. The
Qt `--controls-only` mode remains available as a fallback and for advanced
restart settings. The DM adapter, full Qt viewer, and command-line inspector all
use `dm/stem_stream_protocol.py`, so
multipart validation and array interpretation remain identical.

See [`dm/README.md`](dm/README.md) for the Windows/GMS environment check,
`pyzmq` installation, synthetic-stream test, and execution instructions. The
DM script must be run with **Execute in background** enabled so its receive loop
does not block the DigitalMicrograph user interface. Run the module-path
installer documented there because DM's script editor does not define the
source file path needed to discover adjacent Python modules.

RX assembly is now tile-only (`gather_tile_packets_by_placement`); the legacy
row-based gather and its `--validate-ramp` correctness gate were removed
because LBNL's FPGA cannot emit row-shaped payloads. The test TX still emits
128 row packets/source; the RX drops `row_offset >= 120` as `tile dropped pkts`
and fills the remaining 256 tile samples by wrapping the payload prefix
(`tile_duplicate_prefix_to_simulate_payload: true`). Keep that knob true until
the real FPGA wire payload is confirmed. If the FPGA emits native 4096-sample
tile payloads, update the RX buffer sizes, MTU/packet-size notes, and
`ipv4_len` together before setting it false.

For temporary FPGA diagnostics, `stem_rx.payload_size` specifies the actual
detector-data bytes **after** the 64-byte STEM header. It controls both packet
length validation and the gather kernel's read limit. If omitted, it defaults
to 7680 with prefix duplication enabled, or 8192 with duplication disabled.
Explicit values must be positive, even, and at most 8192 bytes. Synthetic
sources still require their generated 7680-byte or 8192-byte payloads.

If an FPGA sends an 8192-byte UDP payload that includes the 64-byte STEM header,
use this temporary configuration for the resulting 8234-byte Ethernet packet:

```yaml
stem_rx:
  header_size: 42
  payload_size: 8128
  tile_duplicate_prefix_to_simulate_payload: false
```

Set both RX memory regions to `buf_size: 9018` to keep DAQIRI's calculated MTU
at 9000, then restart the supervisor after updating its input YAML. The gather
kernel copies the 4064 available samples into the beginning of each tile and
leaves its final 32 sample positions zero in the raw assembled frame. This
does not recover samples overwritten or omitted by the FPGA, or correct a
shift in sample positions. Dark subtraction and other processing still act on
those zero-filled positions, so use raw burst output to inspect this temporary
format. Missing samples within a received tile do not increment the missing
packet counters. Restore `payload_size: 8192` once the FPGA sends a separate
64-byte header followed by all 4096 detector samples.

### FPGA Link-ID Header Assembly

`configs/stem_rx_igx_fpga_tiles.yaml` selects `stem_rx.header_format: fpga_tiles`
instead of the legacy row-header format. It decodes the 64-byte STEM header
identically on the CPU and GPU: `5A 5A` at bytes 0..1, link ID at byte 2,
tile slot 0..15 at byte 3, little-endian 16-bit firmware frame counter at bytes
4..5, and `A5 A5` at bytes 8..9. Invalid markers, IDs, and slot upper bits are
rejected. The ETH field and idle-cycle filler are ignored, not used as source
IDs or timestamps. ADC payload interpretation is selected separately by
`stem_rx.sample_encoding`, described below.

The provisional ID assignment is:

| Region | Top IDs | Bottom IDs |
| --- | --- | --- |
| ZLP | 0..5 | 128..133 |
| CoreLoss | 6..29 | 134..157 |

Set `assemble_by_arrival: false`, `stem_header_size: 64`, `payload_size: 8192`,
`tile_duplicate_prefix_to_simulate_payload: false`, and `capture_latency: false`.
Keep the outer `header_size: 42` for untagged Ethernet/IPv4/UDP. The packet is
8298 bytes excluding FCS and needs IPv4 MTU 8284 or larger; `buf_size: 9018`
keeps DAQIRI's MTU at 9000. If a flow uses `ipv4_len`, set it to 8284.

**Explicit `expected_tile_ids` are required.** List only the IDs routed to each
receiver, including the bottom-half bit; receiver overrides replace the common
list. For example, if both NICs independently receive IDs 128..135:

```yaml
stem_rx:
  header_format: fpga_tiles
  assemble_by_arrival: false
  header_size: 42
  stem_header_size: 64
  payload_size: 8192
  sample_encoding: twos_complement_12
  tile_duplicate_prefix_to_simulate_payload: false
  capture_latency: false
  fpga_zlp_slot_order: read_then_row
  expected_tile_ids: [128, 129, 130, 131, 132, 133, 134, 135]
```

The example file lists all 60 IDs for a complete two-half detector, not a claim
that every link is connected. Each selected link contributes 16 expected
packets per firmware frame. Unlike the old sparse-source simulator, IDs are
**never compacted**: missing links/halves remain zero in the raw image, and
completeness is measured against the configured ID list. `expected_source_mask`
is ignored in this mode. A complete sparse bucket is not a fully populated
image; dark subtraction can make absent raw pixels nonzero.

For `half = id >> 7`, `link = id & 127`, and `slot = tile_num`, the default map
is (all coordinates are zero-based):

```text
ZLP, link < 6:
    read = slot / 4; vertical_tile = slot % 4
    row = half * 512 + vertical_tile * 128
    col = read * 192 + link * 32
CoreLoss, link >= 6:
    row = half * 512 + slot * 32
    col = 768 + (link - 6) * 128
```

`fpga_zlp_slot_order: row_then_read` instead uses `read = slot % 4` and
`vertical_tile = slot / 4`. Neither option reverses sample order or sensor
rows by itself; the fixed native detector row mapping below acts after tile placement.
Payloads are still assumed row-major within each tile: ADC-channel
deinterleaving and physical alignment shifts are not inferred automatically.

Assembly starts in the counter-aligned bucket containing the first valid
expected packet, rather than waiting up to 7 seconds for counter zero. It
unwraps the 16-bit counter
and preserves packet identity across reordering and loss. Out-of-window late
packets, malformed headers and duplicates have separate counters. Lost packets
leave the correct tile empty instead of shifting later placements. Entirely
missing batch windows can be skipped without retaining bursts indefinitely;
shutdown flushes a final partial bucket with zero padding. A startup bucket
can be incomplete, and gaps of 32768 firmware frames or a transmitter counter
reset require restarting acquisition. Destination-routing gaps are not
distinguished from loss: provide the actual routing pattern when interpreting
missing-packet counters. NIC streams are never joined for assembly.
If destinations alternate every eight firmware frames, use
`frames_per_tensor: 8` for contiguous raw burst captures; a 128-frame bucket
spanning routing gaps may never meet `strict_complete: true`. Empty windows
are counted as missing but do not produce image tensors.

**The spatial map and use of firmware frames as image boundaries are still
provisional.** Frame identity here follows firmware labels, not a verified
sensor exposure, and no one-tile header/payload skew is compensated. Burst HDF5
attributes include `assembly_mode: fpga_tiles`, `mapping_status: provisional`
and the ZLP slot order; live metadata also flags the map as provisional. The
tile geometry is unchanged. Use raw inspection before relying on BLR/dark
calibrations derived for another arrangement.

### Signed ADC Samples

The current FPGA sends **12-bit two's-complement ADC samples in bits 11:0**
of each little-endian 16-bit detector word. Select:

```yaml
stem_rx:
  sample_encoding: twos_complement_12
```

This option is enabled in `stem_rx_igx_fpga_tiles.yaml`. The backward-compatible
default is `uint16`, which leaves all 16 sample bits untouched for legacy test
transmitters. All receivers sharing the processing/output pipeline must use
the same encoding. Changing it requires restarting acquisition, not just
changing a live-view control. The synthetic source remains unsigned.

The existing GPU gather sign-extends bit 11 while placing each sample in its
tile: `0x0000 -> 0`, `0x07ff -> 2047`, `0x0800 -> -2048`, and
`0x0fff -> -1`. Bits 15:12 are ignored, including any existing sign extension.
Packet headers are not modified. This adds no separate kernel, full-frame
conversion pass, or float32 allocation to raw-only acquisition; decoded raw
frames remain two bytes per pixel (`int16`). Missing tiles/samples remain zero.
The gather has separate signed/unsigned specializations, so the unsigned path
does not pay a per-sample decoding branch. Live throughput still needs testing
on the target GPU.

Decoding runs **even with `processor.noop: true` and all corrections disabled**:
it defines the numerical input rather than an optional detector correction.
The fused BLR/dark/mean kernels and live representative/sum kernels accept
`int16` alongside `uint16` and `float32`. Negatives are preserved until an
explicit masking/thresholding step removes them. Raw continuous and burst HDF5
output use signed `int16`; corrected/reduced HDF5 and live-view products remain
float32. Raw bursts are decoded detector values, not byte-preserving packet
captures. Burst metadata records the input wire encoding for network sources.

HDF5 replay detects `int16`, `uint16`, or `float32` from the dataset's type,
including integer signedness. It **does not apply wire decoding again**, even
if an old `stem_rx.sample_encoding` setting remains in the replay YAML. Thus a
signed raw burst can be replayed through the same fused analysis kernels.
Do not reinterpret existing float32 microscopy files as encoded ADC words.

Build new dark frames and masks from signed-decoded acquisitions before using
them for calibration. An old unsigned interpretation near the sign boundary
changes means and variances, not just a removable constant; the previous
walking-dot calibration is not a valid dark reference for this ADC stream.
Startup logs print `sample_encoding=twos_complement_12 raw_dtype=int16` so the
effective configuration can be checked without inferring it from the GUI.

Host checks: `cmake -S cpp_daqiri/tests -B /tmp/stem-host-tests`,
`cmake --build /tmp/stem-host-tests`, then
`ctest --test-dir /tmp/stem-host-tests --output-on-failure`.
On the IGX, rebuild the application image and run
`cpp_daqiri/scripts/run_daqiri_validation.sh hdf5 --image <rebuilt-image>` for
signed replay, raw/burst HDF5, dark correction, BLR, two-sided masking and sums.

### Detector Row Orientation

Both FPGA boards send pattern, metadata, 30 BLR rows, then 480 imaging rows
from the sensor centre outward. After initial tile placement, the following
fixed stream-to-sensor mapping acts across **all ZLP and CoreLoss columns**.
It is an unconditional part of `stem_rx.header_format: fpga_tiles`, not an
optional correction (all row ranges below are inclusive):

| Incoming row range (inclusive) | Fixed destination mapping |
| --- | --- |
| 0..31: top pattern + meta + 30 BLR | Unchanged |
| 32..511: top imaging | `destination_row = 543 - source_row` |
| 512..543: bottom pattern + meta + 30 BLR | `destination_row = 1535 - source_row` |
| 544..1023: bottom imaging | `destination_row = source_row - 32` |

Thus pattern/meta land at rows 0/1 on top and 1023/1022 on bottom; BLR lands
at 2..31 and 1021..992. The first imaging sample lands at row 511 on top
and 512 on bottom, with both imaging streams progressing outward. The
bottom mapping relocates **all 512 rows**; it is not a reversal of just the
last 32 rows. This corrects the bottom-half placement introduced in `cd5d807`.

No extra YAML settings or GUI switches are needed. Rebuild the application and
restart acquisition with the existing `header_format: fpga_tiles` configuration.
If the provisional `flip_top_imaging_rows` or `flip_bottom_reference_rows` keys
were added to an RX config, remove them; they are no longer accepted options.
These reversals define the coordinates received by every downstream operation,
not just the display. Receivers sharing a processor/calibration must use the
same header-derived layout. Legacy test transmitters, synthetic benchmarks,
and arrival-order diagnostics retain their previous placement.

The operation is fused into GPU gather, alongside signed ADC decoding. There
is no extra frame pass, GPU buffer, or kernel launch. It maps global rows,
**not each individual tile**. Thus a 128-row ZLP tile crossing a reference/
imaging boundary is split across the appropriate output blocks; the mapping
remains a bijection with no dropped/duplicated pixels. Top reference pixels
are untouched. Do not additionally apply a GUI-only "Sensor layout fix
(slave)" to these new products: their bottom half is already corrected.
Legacy/synthetic layouts use the original no-orientation kernel specialization.
Actual performance must still be checked on the IGX.

Raw live products and raw bursts already include this placement correction,
even with processor no-op enabled. Their metadata records
`flip_top_imaging_rows`, `flip_bottom_reference_rows`, and
`detector_row_layout_version: 2`; continuous HDF5 output also records these
dataset attributes. The historical bottom flag now denotes the full bottom
stream placement, with the version distinguishing its exact permutation.
These fields describe stored coordinates and
are **metadata, not configuration switches**. Packet IDs, slots, frame counters,
occupancy accounting, and column positions do not change. Tile-coverage tools
must honor the permutation when interpreting oriented image locations.
Raw column sums/means are unchanged by these within-column row permutations;
inspect image rows rather than spectra to confirm the placement change.

**Dark frames and every pixel-indexed mask must match this layout.** The dark
builder preserves the orientation flags and version from raw captures on all
its outputs. Flags without a version denote the old version-1 placement;
an entirely untagged old capture is treated as unflipped. For a live input
using native FPGA placement, the processor rejects calibrations with missing or
mismatching orientation tags (including version) rather than silently
subtracting the wrong rows. A version-1 bottom-oriented dark is **not**
compatible with version-2 native input, even if both boolean flags match.
Old untagged calibrations remain accepted for unflipped legacy/replay inputs.

To reuse a known unflipped or version-1 dark file without acquiring it again,
create a new file with all means, standard deviations and masks migrated to
the current native layout:

```bash
python scripts/conversion/flip_detector_rows.py \
  old_dark.h5 oriented_dark.h5 \
  --to-native-layout
```

The converter streams image datasets one frame at a time, preserves dtypes and
metadata/filters, refuses to overwrite an existing output, and never performs
ADC decoding or dark subtraction. It supports the same conversion for old raw
bursts. It undoes the source's stored layout first (version 1 when old flags
have no version), then applies version 2 and tags the output. Already-native
version-2 images are unchanged by `--to-native-layout`. Individual flip flags
remain available to toggle layout states; they are not naive repeated pixel
flips. In particular, the new bottom permutation is **not self-inverse**.
For new dark calibration, capture new raw data and run the dark builder
directly without any additional conversion.

HDF5 replay treats frame coordinates as already assembled, carries their
orientation flags/version into its outputs, and never repeats this receiver mapping
based on `stem_rx` settings. Calibrations must match the input dataset's tags.
For old raw HDF5, use the converter before replay. Geometry must have 1024 rows
when any flip is enabled.

This change does **not** change the BLR estimator's row-selection convention
or infer pattern/meta row locations. It only implements the confirmed spatial
permutation; BLR sampling parameters and dark/mask algorithms otherwise retain
their existing semantics.

Host file/metadata checks (requires NumPy and h5py):
`python cpp_daqiri/tests/test_frame_row_files.py`.

### Headerless / Invalid-Header FPGA Diagnostics

When the FPGA has not populated real STEM header fields, opt into
`stem_rx.assemble_by_arrival: true`. Each receiver assigns synthetic absolute
frame and tile indices to **every packet received** in NIC delivery order.
It does not read STEM fields, filter source IDs, wait for `row_number == 0`,
discard row offsets 120..127, or unwrap the received row counter. The existing
GPU tile gather, correction kernels, live view, and HDF5 sinks still run.
Header extraction and its GPU/CPU transfers are bypassed, so this is a
receive/gather/processing diagnostic, not a full header-bookkeeping benchmark.

Use the number of enabled bits in `expected_source_mask` to choose the workload:
there are `120 * popcount(mask)` consecutive tiles per synthetic frame. With
`0x0d` that is 360 tiles in slots 0..359; the remaining 600 slots stay zero.
No claim is made about which physical FPGA sources contributed those packets.
Use `0xff` for 960 tiles filling the entire image. At the same incoming packet
rate that choice generates fewer frames and therefore less correction work
per second than the 360-tile test; do not compare the FPS values directly.

The byte layout is independently configurable. If all 8192 UDP payload bytes
are detector samples, including the bytes formerly interpreted as the STEM
header, use:

```yaml
stem_rx:
  assemble_by_arrival: true
  header_size: 42
  stem_header_size: 0
  payload_size: 8192
  tile_duplicate_prefix_to_simulate_payload: false
  expected_source_mask: 13  # 360 tiles/frame; use 255 for all 960
```

If the first 64 UDP payload bytes should still be skipped, instead use
`stem_header_size: 64` and `payload_size: 8128`. Both layouts match the observed
8234-byte Ethernet packet; keep both RX memory regions at `buf_size: 9018`
for MTU 9000. `stem_header_size` defaults to 64 and may only be zero in this
diagnostic mode. `assemble_by_arrival` defaults to false. Apply these settings
to both receivers (including any overriding receiver-specific YAML blocks)
and restart acquisition after rebuilding the receiver/container.
For HDS, also set the NIC split boundary to `header_size + stem_header_size`
(42 or 106 bytes) and size the payload segment for 8192 or 8128 bytes.

For inspection, keep `writer.noop: true` and select
`burst_writer.processing_stage: raw` and/or
`thinned_stream.processing_stage: raw`. These expose uint16 raw bursts or
float32 live-view products without hiding payload structure behind detector
corrections. The normal processor flags still determine which correction
kernels run in the background. To test corrected throughput, leave those
flags enabled and optionally select the corrected output stage. Continuous
full-frame HDF5 writing can itself limit throughput; prefer a short burst.

These are **synthetic frames, not valid detector acquisitions**. Packet loss
and reordering cannot be identified or repaired and shift all subsequent
placements. NIC drop counters remain meaningful, but complete buckets only
mean that enough packets were observed, not that no data was lost. Shutdown
can emit a zero-padded incomplete final bucket. Burst dataset attributes and
live-view metadata label `assembly_mode: arrival_order`; the continuous HDF5
writer does not carry this label. Do not use these frames as dark calibrations
or scientific spectra. This mode is refused for `source: synthetic` and for
packet-stamped latency measurements. Restore header-based assembly once the
FPGA sends valid metadata.

For an HDF5 smoke run, copy the RX config, set `writer.noop: false`, and run at
a low rate. The HDF5 writer is a debug sink, not the throughput default.
Use `scripts/compare_h5_outputs.py` to make the HDS/non-HDS parity check a
pixel-level gate. The HDF5 replay path accepts `uint16`, `int16`, or `float32`
`[frames,H,W]` input datasets. Exact comparisons are strongest for
deterministic replay or `processor.noop:true` uint16 gather output. Reduced
float `/processed` output from DAQIRI vs Holoscan should use relative tolerance
because DAQIRI's CUDA sum order is not bit-identical to `torch::sum(0)`:

```bash
python3 cpp_daqiri/scripts/compare_h5_outputs.py \
    /tmp/stem_rx_igx_loopback.h5 \
    /tmp/stem_rx_igx_loopback_hds.h5 \
    --dataset /processed

python3 cpp_daqiri/scripts/compare_h5_outputs.py \
    /tmp/holoscan_replay_out.h5 \
    /tmp/daqiri_replay_out.h5 \
    --dataset /processed --max-frames 128 --rtol 1e-5
```

`--max-frames` is a deterministic replay-prefix tool. Do not treat a prefix
PASS between two independent live network captures as meaningful unless frame
alignment is independently guaranteed.

The HDS configs are for functional parity, not for the 95 Gbps throughput gate.
Holoscan's checked-in configs leave `split_boundary: false`, and the Holoscan
HDS code consumes one RX queue with two segments rather than a separate
two-queue header/payload pairing. Do not add a DAQIRI-only two-queue HDS path
unless Holoscan grows an equivalent path to compare against.
`run_daqiri_validation.sh hds-wire` is a stress coverage command: it still
requires HDS layout verification, frames assembled, and zero sink drops/errors,
but DPDK missed/out-of-buffer counters are reported rather than treated as a
zero-drop throughput gate.
Multi-receiver HDF5 output intentionally interleaves complete receiver batches
by arrival order through one writer thread. Use separate runs or files if
receiver provenance must be preserved.

DAQIRI HDF5 replay is finite-only and intentionally rejects
`replayer.repeat:true`. Holoscan can repeat/wrap HDF5 replay input, but parity
replay runs should use `repeat:false` on both sides.

## Two-Spark Setup

Configs:

- RX: `configs/stem_rx_spark.yaml`
- RX HDS: `configs/stem_rx_spark_hds.yaml`
- TX: `configs/stem_tx_spark.yaml`

This path remains host-pinned and CPU-header-read by default:

- memory region `kind: "host_pinned"`
- `stem_rx.gpu_header_extract` omitted or false
- HDS variant uses separate host-pinned header/payload regions and verifies
  the observed 106/7680 split on the first non-empty burst

Topology:

| Logical name | Hostname | Role | PCIe NIC |
| --- | --- | --- | --- |
| spark-stacked-01 | `spark-960b` | TX | `0002:01:00.0` |
| spark-stacked-02 | `spark-201a` | RX | `0002:01:00.0` |

Use `0002:01:00.0`, not the kernel-managed `0000:01:00.0` link-local NIC.
The Spark RX pool uses 262144 buffers of 8064 B, so allocate 4 GiB of 2 MiB
hugepages before running:

```bash
sudo sysctl -w vm.nr_hugepages=2048
```

Start RX on `spark-201a` with the TX+RX Spark wrapper:

```bash
cpp_daqiri/scripts/run_spark_daqiri_rx.sh --seconds 14
```

Start TX on `spark-960b` with the matching wrapper:

```bash
cpp_daqiri/scripts/run_spark_daqiri_tx_for_rx.sh --seconds 10 --rate 50
```

For the Spark parity sweep:

```bash
cpp_daqiri/scripts/run_spark_parity_sweep_orchestrated.sh \
    --rates "10 25 50 80" --runs 1 --seconds 8 \
    --outdir cpp_daqiri/benchmarks/sweep_<utc>
```

Latency percentiles are computed as RX `system_clock(now) - epoch_us` from TX
headers. Absolute latency requires synchronized TX/RX clocks; otherwise values
include clock offset, and samples with negative skew are dropped.

Parse sweep logs into `cpp_daqiri/benchmarks/results.md`:

```bash
cpp_daqiri/scripts/parse_spark_parity_results.py \
    --daqiri-tx-dir   cpp_daqiri/benchmarks/sweep_<utc> \
    --daqiri-rx-dir   cpp_daqiri/benchmarks/sweep_<utc> \
    --holoscan-tx-dir cpp_daqiri/benchmarks/logs_tx_<utc> \
    --holoscan-rx-dir cpp_daqiri/benchmarks/logs_rx_<utc> \
    --duration 8
```

## HDF5 replay

The DAQIRI receiver binary can replay finite `uint16`, `int16`, or `float32` HDF5
datasets with shape `[frames,H,W]` through the same `FramePipeline` and fused
CUDA processing kernels used by live network input. The host-side wrapper
generates the container config and bind-mounts all files, so no interactive
container or manual file copies are needed:

```bash
cpp_daqiri/scripts/run_daqiri_hdf5_replay.sh \
    --input /path/to/nio_15pa_spectrum_frames_float32_uncompressed.h5 \
    --dark /path/to/nio_15pa_dark_frame_float32.h5 \
    --output /path/to/nio_15pa_spectrum_processed.h5 \
    --count 256
```

Supplying `--dark` enables dark subtraction, valid-pixel masking, grouped BLR,
and two-sided dynamic masking by default. The input and dark frame must have
the same `H,W` geometry. `processor.noop` remains true unless `--reduce` is
passed, so the default output contains every fully processed input frame.
HDF5 replay validates processing and numerical output, but it is not paced like
a live 100 Gb/s stream and therefore is not a receiver keep-up test.

## Files

| Path | Purpose |
| --- | --- |
| `CMakeLists.txt` | Build options for hello/link-check, TX, RX, and optional HDF5 linkage |
| `common/stem_packet.h` | STEM wire layout and frame geometry |
| `common/stem_synthetic.h` | host/device synthetic packet layout, patterns, and pacing model |
| `common/stem_kernels.{cu,h}` | TX header update, RX header extract, gather, processor kernels |
| `tx/stem_tx_main.cpp` | paced STEM TX |
| `rx/stem_rx_main.cpp` | daqiri RX, frame assembly, output sink |
| `rx/stem_synthetic_source.{cu,h}` | GPU packet-pool generation and assembled-frame validation |
| `rx/stem_synthetic_spectrum.{cu,h}` | synthetic `spectrum` payload: simulated spectra with scripted changes |
| `rx/stem_lookback_tap.{cpp,h}` | optional look-back recorder tap (`STEM_DAQIRI_ENABLE_LOOKBACK`, `lookback:` block); recorder in `../lookback/cpp` |
| `common/stem_counting.{cu,h}` | electron counting kernels: hits per frame as pixel indices |
| `rx/stem_counted_output.{cpp,h}` | optional counted output (`counting:` block): event-list and stempy HDF5 files |
| `rx/stem_hdf5_lock.h` | one lock for all HDF5 calls of the receiver |
| `rx/stem_aux_output.{cpp,h}` | controlled burst and latest-only PUB outputs |
| `rx/stem_control_server.{cpp,h}` | JSON-over-ZeroMQ REP control transport |
| `gui/stem_daq_gui.py` | PySide6 live viewer and DAQ controller |
| `gui/mock_stem_daq.py` | hardware-free synthetic PUB/REP development server |
| `dm/stem_dm_viewer.py` | embedded-Python DigitalMicrograph live viewer/control engine |
| `dm/stem_dm_controls.s` | modeless native DM phase-one control palette |
| `dm/stem_dm_control.py` | persistent-tag mailbox and ZeroMQ control bridge |
| `dm/stem_stream_protocol.py` | shared thinned-stream multipart decoder |
| `scripts/compare_h5_outputs.py` | pixel-level HDF5 parity comparator |
| `configs/stem_rx_igx_production.yaml` | IGX RX-only production config |
| `configs/stem_rx_igx_fpga_dual.yaml` | Dual-interface IGX FPGA production config |
| `configs/stem_rx_igx_loopback.yaml` | IGX hardware-loopback RX config |
| `configs/stem_rx_igx_loopback_hds.yaml` | IGX hardware-loopback RX config with HDS |
| `configs/stem_replay_hdf5.yaml` | finite uint16/int16/float32 HDF5 replay config for processor parity |
| `configs/stem_rx_synthetic.yaml` | one-to-eight-receiver GPU processing-capacity benchmark |
| `scripts/validate_synthetic_rx.py` | no-NIC GPU/HDF5 correctness and wrap validation |
| `configs/synthetic_benchmark/*.yaml` | reproducible local smoke/profile, B200 validation, paced 800-Gbit/s, and maximum-rate runs |
| `scripts/build_synthetic_benchmark_image.sh` | portable x86_64 DAQIRI/STEM benchmark image build |
| `scripts/run_synthetic_benchmark.sh` | direct synthetic run with configuration, identity, logs, and GPU telemetry |
| `scripts/run_synthetic_benchmark_native.sh` | no-Docker synthetic runner for an already-running Runpod container |
| `scripts/run_b200_benchmark_suite.sh` | one-command Docker or `--native` validation, 800-Gbit/s, and maximum-rate B200 qualification |
| `scripts/run_daqiri_hdf5_replay.sh` | one-shot Docker wrapper for finite HDF5 processing |
| `scripts/run_daqiri_validation.sh` | repeatable HDF5, config, live, writer, and HDS validation gates |
| `configs/stem_tx_igx_loopback.yaml` | IGX hardware-loopback TX config |
| `configs/stem_{tx,rx}_spark.yaml` | two-Spark configs |
| `configs/stem_rx_spark_hds.yaml` | two-Spark RX config with HDS |
| `scripts/run_igx_loopback.sh` | single-box IGX loopback wrapper |
| `scripts/run_spark_*.sh` | Spark TX-only, TX+RX, Holoscan RX validation, and parity-sweep wrappers |

## Sensor remap (receiver-side column/row remap)

The receiver can put the pixels into sensor order as the very first operation, in the tile gather (`stem_gather_tile_packets_by_placement`),
as if the FPGA did it. Dark subtraction, BLR, bursts, the live view and the cumulative all see the remapped frame, and
the GUI applies no map. Selected at start-up in the supervisor YAML:

```yaml
sensor_remap:
  map: none            # none | 10c-site1-H5 (installation site) | 10c (LBNL)
  file: /data/darks/sensor_remaps.json
```

* Tables: `configs/sensor_remaps.json`, generated from `gui/sensor_column_map.json` by `scripts/make_receiver_remap.py`
  (`col[native] -> sensor column`, `vflip[sensor column]` = flip that column vertically after the row orientation; FNV-1a hash stored and checked).
* The four ZLP read passes stay side by side (columns 0-767, each permuted like the 192-column GUI block); the core is columns 768-3839. Frames
  stay 1024 x 3840; the GUI averages the ZLP passes for display.
* The 16-column (core) and 4-column (ZLP) BLR groups stay aligned groups after the remap, so the BLR kernel is unchanged.
* The dark frame and the valid-pixel mask stored in it are NOT converted: retake the dark after changing the map (burst files and the state carry `sensor_remap` name + hash; the dark records its map in `dark_meta_json`, a runtime load of a dark taken with another map is refused unless `force`).
* GUI: Apply on restart tab -> Sensor map; it only offers maps the receiver lists (`state.sensor_remap.available`).
* Tests: `tests/test_sensor_remap.py` (tables == GUI map, groups, C++ helper), `tests/test_sample_kernels.py` (emulated gather == NumPy).

## Supervisor safety nets (restore last good, saved settings)

* **Restore last good.** The supervisor snapshots the config every child is started with. After the child has answered the control endpoint for
  `STEM_DAQIRI_STABLE_AFTER_SECONDS` (20 s) the snapshot becomes the *last good* config (`STEM_DAQIRI_LAST_GOOD_CONFIG`, default
  `/tmp/stem_daqiri_last_good.yaml`). If a restarted child exits unexpectedly before that point (missing dark/mask file, GPU memory, invalid
  combination ...), the supervisor restarts the last good config and reports it in `state.supervisor.restart_guard`
  (`rolled_back`, `failure_id`, `failure`); the GUI shows a dialog once per failure. Decision logic: `supervisor/stem_restart_guard.h`
  (`tests/test_restart_guard.cpp`); end-to-end with a fake child: `tests/supervisor_e2e/test_supervisor_rollback.py <supervisor binary>`
  (build the supervisor with `-DSTEM_DAQIRI_HAVE_ZMQ`, needs yaml-cpp and zmq).
* **Saved settings.** Set `STEM_DAQIRI_LAST_GOOD_CONFIG=/data/.runtime_state.yaml` (the burst folder) and the last good settings survive container
  restarts: at start the supervisor copies the blocks `processor, burst_writer, thinned_stream, stem_rx, writer, num_receivers,
  sensor_remap, receiver0..3` (override with `STEM_DAQIRI_PERSIST_KEYS`) from the saved file over the base YAML. Not restored when
  `STEM_DAQIRI_FRESH=1`, when the marker `<saved file>.fresh` exists (consumed), or when the base YAML is newer than the saved file. If the
  restored settings do not start, the base YAML is used and the saved file is kept as `.failed`.

## Runtime dark / BLR / burst stage (float mode)

`processor.always_float: true` (+ `burst_writer.any_stage: true`) makes the receiver always run the float32 path with a zero-filled dark and BLR
baseline buffers. Then, without a restart: `set_runtime {"processor": {"subtract_dark_frame": b, "apply_blr_correction": b,
"dark_frame_path": p, "dark_frame_dataset": d}}` switches the flags and/or loads a dark (double-buffered, published atomically between buckets);
a flag cannot be switched off while the burst/live stage needs it (`dark_subtracted`: dark; `dark_blr`: dark + BLR); and the burst file type
follows the stage per capture (int16 for raw, float32 otherwise). State: `processor_state{always_float, runtime_switchable,
subtract_dark_frame, apply_blr_correction, dark_loaded, dark_path, dark_loaded_unix}`. The supervisor saves the child's effective config while it
is stable, so runtime changes also survive restarts. GUI: Runtime tab -> Processing; with float mode Take dark / Align frames / Full bring-up no
longer restart the receiver for the burst type, and a dark is loaded without a restart. Costs: float32 slot buffers (2 GB per 128-frame slot)
and one float pass per bucket. Enable with `windows_tools/igx_floatmode_on.bat` (off: `igx_floatmode_off.bat`).

Runtime dark/BLR changes are refused while the burst writer is armed or writing (a capture would mix settings), and every burst file
carries a `processing_state` attribute (dark/BLR flags, dark file). The supervisor probes the child itself every 3 s (so the last-good
promotion and the saving of runtime settings do not depend on a connected GUI), and never saves `burst_writer.start_armed: true`.
