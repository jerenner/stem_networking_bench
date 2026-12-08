#!/bin/bash
# READ-ONLY (runs on igx-daq2): dot_map.py on the newest dots_*.csv written by dot_hunt (or the file named in $1).
CSVDIR=~/claude_work/ramp
HERE="$(cd "$(dirname "$0")" && pwd)"
CSV="${1:-$(ls -t $CSVDIR/dots_*.csv 2>/dev/null | head -1)}"
echo "host $(hostname) $(date)"
[ -z "$CSV" ] || [ ! -f "$CSV" ] && { echo "no dots_*.csv in $CSVDIR (run dot_hunt.bat first)"; exit 1; }
echo "csv: $CSV ($(wc -l < "$CSV") lines, $(ls -l --time-style=+%F_%T "$CSV" | awk '{print $6}'))"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy found"; exit 1; }
"$PY" -u "$HERE/dot_map.py" "$CSV"
echo "-- finished $(date +%T)"
