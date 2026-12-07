#!/bin/bash
# READ-ONLY (runs on igx-daq2): ramp_check.py on the RAW burst files written in the last MINUTES (default 10) of ~/jrenner/stem_daqiri_run/bursts.
# usage: bash ramp_run.sh <label> [minutes]      CSV of all deviations stays on igx-daq2 in ~/claude_work/ramp/
LABEL="${1:-ramp}"; MIN="${2:-10}"
mkdir -p ~/claude_work/ramp; LOG=~/claude_work/ramp/last.log
exec > >(tee "$LOG") 2>&1
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "host $(hostname) $(date)   label=$LABEL   files written in the last $MIN min"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "python: $PY"
FILES=$(find "$BURSTS" -maxdepth 2 -name '*raw*.h5' -mmin -"$MIN" 2>/dev/null | sort)
if [ -z "$FILES" ]; then echo "no raw burst files newer than $MIN min in $BURSTS (arm RAW bursts in the GUI first)"; exit 0; fi
echo "-- files:"; for f in $FILES; do ls -l --time-style=+%F_%T "$f" | awk '{print "  "$6"  "$5"  "$7}'; done
CSV=~/claude_work/ramp/${LABEL}_$(date +%Y%m%d_%H%M%S).csv
echo "-- csv: $CSV"
echo "-- analysing $(echo "$FILES" | wc -l) file(s) at $(date +%T); the report is printed when all are done"
"$PY" -u "$HERE/ramp_check.py" $FILES --csv "$CSV"
echo "-- finished $(date +%T)"
echo "-- csv size: $(wc -l < "$CSV" 2>/dev/null) lines; first 15:"; head -15 "$CSV" 2>/dev/null | cut -c1-200
