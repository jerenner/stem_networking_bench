#!/bin/bash
# READ-ONLY (igx-daq2): colpat_profiles.py over today's burst set -> ~/claude_work/colpat/colpat_data_results.txt (npz) + log. ~5-10 min.
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/colpat
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "host $(hostname) $(date)"
"$PY" -u "$HERE/colpat_profiles.py" "$BURSTS" ~/claude_work/colpat/colpat_data.npz
cp ~/claude_work/colpat/colpat_data.npz ~/claude_work/colpat/colpat_data_results.txt
echo "-- finished $(date +%T)"
