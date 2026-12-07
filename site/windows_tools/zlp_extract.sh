#!/bin/bash
# READ-ONLY (runs on igx-daq2): reduce the ZLP-sweep bursts (rx0) to ~40 MB of arrays -> ~/claude_work/zlp/zlp_data_rx<N>.npz (N = first argument, default 0)
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/zlp
echo "host $(hostname) $(date -u) UTC"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
RX=${1:-0}
"$PY" "$HERE/zlp_extract.py" "$BURSTS" ~/claude_work/zlp/zlp_data_rx${RX}.npz $RX 0 19
ls -l ~/claude_work/zlp/zlp_data_rx${RX}.npz
