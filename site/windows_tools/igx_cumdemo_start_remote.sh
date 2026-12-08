#!/bin/bash
# Runs ON igx-daq2 (interactive ssh -t; you type the sudo password). Starts the NEW image's SYNTHETIC receiver on the REAL ports
# 5556 (data) / 5557 (control) so the GUI can connect and show the Cumulative tab with synthetic data. No NIC/FPGA used.
# The production receiver must be stopped. Stop the demo with igx_cumdemo_stop.bat. Production image untouched.
IMG=stem_daqiri:cumulative
W=$HOME/claude_work/cumtest
mkdir -p "$W"; cd "$W"
if ss -ltn | grep -qE ':(5556|5557) '; then echo "Ports 5556/5557 are in use (production receiver or a previous demo). Stop it first."; exit 1; fi
sudo -v || exit 1
DARK=$HOME/jrenner/stem_daqiri_run/walking_dot_dark_frame.h5
[ -f "$DARK" ] || { echo "missing $DARK"; exit 1; }
cat > cfg_demo.yaml <<EOF
%YAML 1.2
---
source: "synthetic"
num_receivers: 2
synthetic:
  mode: "packet"
  gpu_device: 0
  rate_mode: "limited"
  target_gbps_per_receiver: 20.0
  duration_seconds: -1
  buckets_per_receiver: 0
  packets_per_burst: 16384
  payload_pattern: "walking_dot"
  validate_output: false
  report_interval_seconds: 5.0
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
  endpoint: "tcp://*:5556"
  topic_prefix: "stem"
  total_refresh_hz: 4.0
  representative_frame_index: 64
  include_representative_frame: true
  include_bucket_sum: true
  include_cumulative: true
  queue_depth: 2
  threshold: {zlp: 0.0, core_loss: 0.0}
control:
  enabled: true
  start_acquisition: true
  endpoint: "tcp://*:5557"
  runtime_config_path: "/tmp/cumdemo_runtime.yaml"
EOF
sudo docker rm -f cumdemo >/dev/null 2>&1
sudo docker run -d --name cumdemo --network host --ipc=host --gpus all --ulimit memlock=-1 \
  -v "$W/cfg_demo.yaml:/run/cfg.yaml:ro" -v "$DARK:/calibration/dark.h5:ro" $IMG /opt/stem_daqiri/bin/stem_daqiri_rx /run/cfg.yaml >/dev/null
sleep 8
sudo docker ps --filter name=cumdemo --format 'demo container: {{.Status}}'
ss -ltn | grep -E ':(5556|5557) ' || echo "WARNING: ports not listening yet; check: sudo docker logs cumdemo"
echo
echo "SYNTHETIC DEMO RUNNING (not real data). Start the GUI on the PC (run_gui_daq.bat), open the 'Cumulative' tab,"
echo "press 'Restart accumulation'. When finished run igx_cumdemo_stop.bat, then rx_start_igxdaq2.bat for production."
