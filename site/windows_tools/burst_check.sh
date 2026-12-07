#!/bin/bash
# READ-ONLY (runs on igx-daq2): analyse the newest RAW burst file of each receiver for zero-filled (missing) data.
# Finds a python with numpy+h5py, picks the newest raw rx0 and rx1 burst files in ~/jrenner/stem_daqiri_run/bursts.
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "host $(hostname) $(date)"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then echo "no python with numpy+h5py found (tried python3 and the GUI venvs)"; exit 1; fi
echo "python: $PY"
echo "-- newest burst files (age):"
ls -lt --time-style=+%F_%T "$BURSTS"/*.h5 2>/dev/null | head -8
FILES=()
for r in 0 1; do
  f=$(ls -t "$BURSTS"/*rx${r}_*raw*.h5 2>/dev/null | head -1)
  [ -n "$f" ] && FILES+=("$f") && echo "rx$r -> $f ($(stat -c %y "$f" | cut -c1-19) local igx time, UTC)"
done
if [ ${#FILES[@]} -eq 0 ]; then echo "no *rx<N>_*raw*.h5 burst files found (arm a RAW burst in the GUI first)"; exit 0; fi
"$PY" "$HERE/burst_check.py" "${FILES[@]}"
