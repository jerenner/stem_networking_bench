#!/bin/bash
# Runs ON igx-daq2 (interactive ssh -t: you type the sudo password). Tests the image stem_daqiri:bpf (receiver with the BAD-PIXEL FILTER):
#  1. CORRECTNESS: replay a real raw burst (HDF5 replay, no NIC) through the receiver with the filter enabled and compare the raw_filtered burst
#     bit for bit with the CPU reference (compare_bad_pixel_burst.py); the unfiltered raw burst must equal the input; startup must REFUSE
#     raw_filtered when the filter is disabled.
#  2. SPEED (only if the production receiver is stopped): synthetic source at maximum rate, filter off vs on.
# Nothing is installed; the production receiver and images are untouched.
IMG=stem_daqiri:bpf
W=$HOME/claude_work/bpftest
mkdir -p "$W/out"; cd "$W"
LOG=$W/test_$(date +%Y%m%d_%H%M%S).log
exec > >(tee "$LOG") 2>&1
trap 'sleep 1; cp "$LOG" "$W/latest.log" 2>/dev/null' EXIT      # the log comes back even when the script stops early
echo "host $(hostname) $(date)  image $IMG"
sudo -v || exit 1
sudo docker image inspect $IMG >/dev/null 2>&1 || { echo "image $IMG not found (run igx_bpf_build.bat)"; exit 1; }
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py on the host"; exit 1; }
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
BURSTS=$HOME/jrenner/stem_daqiri_run/bursts
INPUT=$(ls -t $BURSTS/stem_burst_rx0_*_raw.h5 2>/dev/null | head -1)
[ -n "$INPUT" ] || { echo "no raw rx0 burst in $BURSTS to replay (take one in the GUI, stage raw)"; exit 1; }
echo "replay input: $INPUT ($(ls -l --time-style=+%F_%T "$INPUT" | awk '{print $6}'))"
rm -f "$W"/out/*.h5
echo "== mask =="
# an earlier failed run left a DIRECTORY named mask.h5 (docker creates missing bind-mount sources as root-owned dirs): remove it
[ -d "$W/mask.h5" ] && { echo "removing stale directory $W/mask.h5"; sudo rm -rf "$W/mask.h5"; }
MASK=$W/mask_ch37.h5
rm -f "$MASK"
"$PY" "$W/make_bad_pixel_mask.py" "$MASK"
[ -f "$MASK" ] || { echo "mask was not created: stopping (nothing was run)"; exit 1; }

mkreplay() {  # $1=cfg file  $2=stage  $3=filter enabled (true/false)
cat > "$W/$1" <<EOC
%YAML 1.2
---
source: "hdf5"
replayer:
  filepath: "/in/input.h5"
  dataset_name: "/frames"
  repeat: false
  start_frame: 0
  frames_per_tensor: 128
  count: 128
processor:
  noop: true
  subtract_dark_frame: false
writer:
  filepath: "/out/unused.h5"
  dataset_name: "/processed"
  noop: true
  num_concurrent: 3
bad_pixel_filter:
  enabled: $3
  mask_path: "/in/mask.h5"
  threshold: 64
  radius: 2
burst_writer:
  enabled: true
  start_armed: true
  processing_stage: "$2"
  filepath_template: "/out/$2_rx{receiver}_{capture}_{stage}.h5"
  dataset_name: "/frames"
  buckets_per_capture: 1
  capture_count: 1
  rearm_after_write: false
  strict_complete: false
  threshold: {zlp: 0.0, core_loss: 0.0}
thinned_stream:
  enabled: false
EOC
}
replay() {  # $1=cfg
  sudo docker run --rm --network host --ipc=host --gpus all --ulimit memlock=-1 \
    -v "$INPUT:/in/input.h5:ro" -v "$MASK:/in/mask.h5:ro" -v "$W/$1:/run/cfg.yaml:ro" -v "$W/out:/out" \
    $IMG /opt/stem_daqiri/bin/stem_daqiri_rx /run/cfg.yaml 2>&1 | grep -v -E "^\[INFO\]" | tail -${2:-12}
  return ${PIPESTATUS[0]}
}

echo; echo "################ 1a. replay, filter ENABLED, burst stage raw_filtered ################"
mkreplay cfg_filtered.yaml raw_filtered true
replay cfg_filtered.yaml 14
echo; echo "################ 1b. replay, filter ENABLED, burst stage raw (must stay UNFILTERED) ################"
mkreplay cfg_raw.yaml raw true
replay cfg_raw.yaml 6
ls -l "$W"/out/ 2>&1 | tail -6
F=$(ls "$W"/out/raw_filtered_rx0_*_raw_filtered.h5 2>/dev/null | head -1)
R=$(ls "$W"/out/raw_rx0_*_raw.h5 2>/dev/null | head -1)
echo; echo "################ 1c. bit-exact comparison with the CPU reference ################"
if [ -n "$F" ] && [ -n "$R" ]; then
  "$PY" "$W/compare_bad_pixel_burst.py" "$INPUT" "$MASK" "$F" "$R"; echo "comparison exit code: $?"
else
  echo "missing receiver output files (filtered: '$F' raw: '$R')"
fi
echo; echo "################ 1d. raw_filtered with the filter DISABLED must be refused at startup ################"
mkreplay cfg_refuse.yaml raw_filtered false
replay cfg_refuse.yaml 6; echo "receiver exit code (non-zero expected): $?"

if ss -ltn | grep -qE ':(5556|5557) '; then
  echo; echo "Production receiver is running (ports 5556/5557): speed test SKIPPED (stop it with rx_stop_igxdaq2.bat and rerun to measure)."
else
DARK=$HOME/jrenner/stem_daqiri_run/walking_dot_dark_frame.h5
[ -f "$DARK" ] || { echo "missing $DARK"; exit 1; }
mkperf() {  # $1=filter enabled
cat > "$W/cfg_perf.yaml" <<EOC
%YAML 1.2
---
source: "synthetic"
num_receivers: 2
synthetic:
  mode: "packet"
  gpu_device: 0
  rate_mode: "maximum"
  target_gbps_per_receiver: 40.0
  duration_seconds: 30
  buckets_per_receiver: 0
  packets_per_burst: 16384
  payload_pattern: "ramp"
  validate_output: false
  report_interval_seconds: 1.0
stem_rx:
  frames_per_tensor: 128
  expected_source_mask: 255
  header_size: 42
  payload_size: 8192
  sample_encoding: "twos_complement_12"
  gpu_header_extract: true
  tile_duplicate_prefix_to_simulate_payload: false
  batch_close_slack_packets: 512
processor:
  noop: true
  subtract_dark_frame: true
  dark_frame_path: "/calibration/dark.h5"
  dark_frame_dataset: "/processed"
bad_pixel_filter:
  enabled: $1
  mask_path: "/in/mask.h5"
writer:
  noop: true
  filepath: "/data/stem_synthetic.h5"
  dataset_name: "/frames"
  num_concurrent: 3
burst_writer:
  enabled: false
thinned_stream:
  enabled: true
  start_publishing: true
  processing_stage: "dark_subtracted"
  endpoint: "tcp://*:5586"
  topic_prefix: "stem"
  total_refresh_hz: 10.0
  include_representative_frame: true
  include_bucket_sum: true
  include_cumulative: true
  queue_depth: 2
  threshold: {zlp: 0.0, core_loss: 0.0}
control:
  enabled: true
  start_acquisition: true
  endpoint: "tcp://*:5587"
  runtime_config_path: "/tmp/bpftest_runtime.yaml"
EOC
}
perf() {  # $1=label $2=filter enabled
  mkperf "$2"
  sudo docker rm -f bpftest_perf >/dev/null 2>&1
  sudo docker run -d --name bpftest_perf --network host --ipc=host --gpus all --ulimit memlock=-1 \
    -v "$W/cfg_perf.yaml:/run/cfg.yaml:ro" -v "$MASK:/in/mask.h5:ro" -v "$DARK:/calibration/dark.h5:ro" $IMG /opt/stem_daqiri/bin/stem_daqiri_rx /run/cfg.yaml >/dev/null
  ( nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > "$W/smi_$1.csv" 2>/dev/null & echo $! > "$W/smi.pid" )
  sleep 40
  kill "$(cat "$W/smi.pid")" 2>/dev/null
  sudo docker logs bpftest_perf > "$W/perf_$1.log" 2>&1
  sudo docker rm -f bpftest_perf >/dev/null 2>&1
  echo "--- $1: last report lines ---"; grep -v -E "^\[INFO\]" "$W/perf_$1.log" | tail -6
  echo "--- $1: GPU utilisation % / MiB (mean over run) ---"
  awk -F', ' 'NF==2 && $1>0 {u+=$1; m+=$2; n++} END {if(n) printf "mean util %.1f %%, mean mem %.0f MiB over %d samples\n", u/n, m/n, n; else print "no nvidia-smi samples"}' "$W/smi_$1.csv"
}
echo; echo "################ 2. SPEED: synthetic, maximum rate, filter OFF vs ON (30 s each) ################"
perf off false
perf on true
fi
echo; echo "== log saved: $LOG =="
sleep 2; cp "$LOG" "$W/latest.log"
