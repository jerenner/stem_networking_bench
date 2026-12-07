#!/bin/bash
# READ-ONLY (runs on igx-daq2): the SAME dot finder on the bad-pixel test's unfiltered raw burst and its filtered burst, side by side.
# Expects the files left by igx_bpf_test.bat in ~/claude_work/bpftest/out/. No sudo.
D=~/claude_work/bpftest/out
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "host $(hostname) $(date)"
ls -l $D/*.h5 2>&1
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py"; exit 1; }
R=$(ls $D/raw_rx0_*_raw.h5 2>/dev/null | head -1); F=$(ls $D/raw_filtered_rx0_*_raw_filtered.h5 2>/dev/null | head -1)
[ -n "$R" ] && [ -n "$F" ] || { echo "test output files not found in $D (run igx_bpf_test.bat first)"; exit 1; }
echo; echo "######## BEFORE (unfiltered raw = the replayed input) ########"
"$PY" -u "$HERE/dot_hunt.py" "$R" --thresh 64
echo; echo "######## AFTER (raw_filtered) ########"
"$PY" -u "$HERE/dot_hunt.py" "$F" --thresh 64
echo "-- finished $(date +%T)"
