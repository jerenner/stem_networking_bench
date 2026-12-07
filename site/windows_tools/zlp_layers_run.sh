#!/bin/bash
# READ-ONLY (igx-daq2): zlp_layers.py over the bursts 131-137 (ZLP processing layers, 2026-11-12). Reads ~20 GB: about 10-15 minutes.
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/zlp_layers
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "host $(hostname) $(date)"
df -h ~ | tail -1
"$PY" -u "$HERE/zlp_layers.py" "$BURSTS" ~/claude_work/zlp_layers/zlp_layers.npz "$@" || exit 1
cp ~/claude_work/zlp_layers/zlp_layers.npz ~/claude_work/zlp_layers/zlp_layers_data_results.txt
echo "-- finished $(date +%T)"
