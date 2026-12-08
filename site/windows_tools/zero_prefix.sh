#!/bin/bash
# READ-ONLY (runs on igx-daq2): zero block at the start of the newest burst files (all stages, both receivers).
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "host $(hostname) $(date)"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then echo "no python with numpy+h5py found"; exit 1; fi
echo "python: $PY"
mapfile -t FILES < <(ls -t "$BURSTS"/*.h5 2>/dev/null | head -8)
if [ ${#FILES[@]} -eq 0 ]; then echo "no burst files in $BURSTS"; exit 0; fi
"$PY" "$HERE/zero_prefix.py" "${FILES[@]}"
