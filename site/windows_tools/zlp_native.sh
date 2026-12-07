#!/bin/bash
# READ-ONLY (runs on igx-daq2): per-frame analysis of the ZLP block of a few bursts -> ~/claude_work/zlp/zlp_native_rx<N>.npz
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
RX=${1:-0}; LIST=${2:-9,12,13}
echo "host $(hostname) $(date -u) UTC"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
mkdir -p ~/claude_work/zlp
"$PY" "$HERE/zlp_native.py" "$BURSTS" ~/claude_work/zlp/zlp_native_rx${RX}.npz $RX "$LIST"
ls -l ~/claude_work/zlp/zlp_native_rx${RX}.npz
