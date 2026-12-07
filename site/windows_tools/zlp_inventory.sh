#!/bin/bash
# READ-ONLY (runs on igx-daq2): inventory of burst files changed recently (metadata only).
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
AGE=${1:-720}
echo "host $(hostname) $(date -u) UTC"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "python: $PY"
"$PY" "$HERE/zlp_inventory.py" "$BURSTS" "$AGE"
