#!/bin/bash
# Runs ON igx-daq2 (interactive ssh -t; you type the sudo password). Tests the image stem_daqiri:cumulative with the SYNTHETIC
# source (no NIC/FPGA): 1) correctness (cum_check.py), 2) speed A/B with cumulative off vs on. The production receiver must be
# stopped first (rx_stop_igxdaq2.bat). Nothing is installed; production image stem_daqiri:burst-zmq is untouched.
IMG=stem_daqiri:cumulative
W=$HOME/claude_work/cumtest
mkdir -p "$W"; cd "$W"
LOG=$W/test_$(date +%Y%m%d_%H%M%S).log
exec > >(tee "$LOG") 2>&1
echo "host $(hostname) $(date)  image $IMG"
if ss -ltn | grep -qE ':(5556|5557) '; then echo "Production receiver still running (ports 5556/5557 in use). Run rx_stop_igxdaq2.bat first."; exit 1; fi
sudo -v || exit 1
sudo docker image inspect $IMG >/dev/null 2>&1 || { echo "image $IMG not found"; exit 1; }
DARK=$HOME/jrenner/stem_daqiri_run/walking_dot_dark_frame.h5
[ -f "$DARK" ] || { echo "missing $DARK"; exit 1; }

mkcfg() {  # $1=file $2=rate_mode $3=duration $4=include_cumulative
cat > "$1" <<EOF
%YAML 1.2
---
source: "synthetic"
num_receivers: 2
synthetic:
  mode: "packet"
  gpu_device: 0
  rate_mode: "$2"
  target_gbps_per_receiver: 40.0
  duration_seconds: $3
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
  gpu_header_extract: true
  tile_duplicate_prefix_to_simulate_payload: false
  batch_close_slack_packets: 512
processor:
  noop: true
  subtract_dark_frame: true
  dark_frame_path: "/calibration/dark.h5"
  dark_frame_dataset: "/processed"
  apply_valid_pixel_mask: false
  apply_blr_correction: false
  apply_dynamic_half_column_mask: false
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
  representative_frame_index: 64
  include_representative_frame: true
  include_bucket_sum: true
  include_cumulative: $4
  queue_depth: 2
  threshold: {zlp: 0.0, core_loss: 0.0}
control:
  enabled: true
  start_acquisition: true
  endpoint: "tcp://*:5587"
  runtime_config_path: "/tmp/cumtest_runtime.yaml"
EOF
}
run_rx() {  # $1=cfg $2=name
  sudo docker rm -f "$2" >/dev/null 2>&1
  sudo docker run -d --name "$2" --network host --ipc=host --gpus all --ulimit memlock=-1 \
    -v "$W/$1:/run/cfg.yaml:ro" -v "$DARK:/calibration/dark.h5:ro" $IMG /opt/stem_daqiri/bin/stem_daqiri_rx /run/cfg.yaml >/dev/null
}

echo; echo "################ 1. CORRECTNESS (synthetic, 40 Gbps/receiver, dark_subtracted, cumulative on) ################"
mkcfg cfg_check.yaml limited 70 true
run_rx cfg_check.yaml cumtest_rx
sleep 12
sudo docker ps --filter name=cumtest_rx --format 'receiver container: {{.Status}}'
sudo docker run --rm --network host -v "$W/cum_check.py:/check.py:ro" $IMG python3 /check.py
CHECK_RC=$?
sudo docker logs --tail 25 cumtest_rx 2>&1 | grep -v -E "^\[INFO\]" | tail -15
sudo docker rm -f cumtest_rx >/dev/null 2>&1
echo "correctness exit code: $CHECK_RC"

perf() {  # $1=label $2=include_cumulative
  mkcfg cfg_perf.yaml maximum 30 "$2"
  run_rx cfg_perf.yaml cumtest_perf
  ( nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > "$W/smi_$1.csv" 2>/dev/null & echo $! > "$W/smi.pid" )
  sleep 40
  kill "$(cat "$W/smi.pid")" 2>/dev/null
  sudo docker logs cumtest_perf > "$W/perf_$1.log" 2>&1
  sudo docker rm -f cumtest_perf >/dev/null 2>&1
  echo "--- $1: last report lines ---"; grep -v -E "^\[INFO\]" "$W/perf_$1.log" | tail -6
  echo "--- $1: GPU utilisation % / MiB (mean over run) ---"
  awk -F', ' 'NF==2 && $1>0 {u+=$1; m+=$2; n++} END {if(n) printf "mean util %.1f %%, mean mem %.0f MiB over %d samples\n", u/n, m/n, n; else print "no nvidia-smi samples"}' "$W/smi_$1.csv"
}
echo; echo "################ 2. SPEED: maximum rate, cumulative OFF vs ON (30 s each) ################"
perf off false
perf on true
echo; echo "== log saved: $LOG =="
sleep 2; cp "$LOG" "$W/latest.log"
