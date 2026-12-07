#!/bin/bash
# READ-ONLY (igx-daq2): bpf_unreplaced.py on the bad-pixel test outputs in ~/claude_work/bpftest/ (no sudo).
D=~/claude_work/bpftest
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "host $(hostname) $(date)"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py"; exit 1; }
R=$(ls $D/out/raw_rx0_*_raw.h5 2>/dev/null | head -1); F=$(ls $D/out/raw_filtered_rx0_*_raw_filtered.h5 2>/dev/null | head -1)
[ -n "$R" ] && [ -n "$F" ] && [ -f "$D/mask_ch37.h5" ] || { echo "test files missing in $D (run igx_bpf_test.bat first)"; exit 1; }
"$PY" -u "$HERE/bpf_unreplaced.py" "$R" "$D/mask_ch37.h5" "$F"
echo "-- finished $(date +%T)"
