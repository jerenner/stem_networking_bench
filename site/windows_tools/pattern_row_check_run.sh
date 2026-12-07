#!/bin/bash
# READ-ONLY (igx-daq2): pattern_row_check.py on the newest raw / raw_filtered burst of each receiver (burst must be taken UNDER a sensor map and AFTER Align frames).
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "host $(hostname) $(date)"
FILES=""
for rx in 0 1; do
  f=$(ls -t $BURSTS/stem_burst_rx${rx}_*_raw_filtered.h5 $BURSTS/stem_burst_rx${rx}_*_raw.h5 $BURSTS/darks/raw/*_rx${rx}_*_raw*.h5 2>/dev/null | head -1)
  [ -n "$f" ] && FILES="$FILES $f"
done
[ -z "$FILES" ] && { echo "no raw/raw_filtered burst files found"; exit 1; }
echo "bursts (newest first per receiver):$FILES"
"$PY" -u "$HERE/pattern_row_check.py" $BURSTS/darks/sensor_remaps.json $FILES
echo "-- finished $(date +%T)"
