#!/bin/bash
# READ-ONLY (runs on igx-daq2): dot_hunt.py on the RAW burst files written in the last MINUTES (default 10) of ~/jrenner/stem_daqiri_run/bursts.
# usage: bash dot_run.sh <label> [minutes] [threshold]     CSV of the dots stays on igx-daq2 in ~/claude_work/ramp/
LABEL="${1:-dots}"; MIN="${2:-10}"; TH="${3:-64}"
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/ramp; exec > >(tee ~/claude_work/ramp/last_dots.log) 2>&1
echo "host $(hostname) $(date)   label=$LABEL   files written in the last $MIN min   threshold=$TH"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
FILES=$(find "$BURSTS" -maxdepth 2 -name '*raw*.h5' -mmin -"$MIN" 2>/dev/null | sort)
[ -z "$FILES" ] && { echo "no raw burst files newer than $MIN min in $BURSTS"; exit 0; }
echo "-- files:"; for f in $FILES; do ls -l --time-style=+%F_%T "$f" | awk '{print "  "$6"  "$5"  "$7}'; done
CSV=~/claude_work/ramp/dots_${LABEL}_$(date +%Y%m%d_%H%M%S).csv
echo "-- csv: $CSV   (frame,row,col,raw,median,delta,xor12hex; rows<512 = top half)"
"$PY" -u "$HERE/dot_hunt.py" $FILES --thresh "$TH" --csv "$CSV"
echo "-- finished $(date +%T); csv lines: $(wc -l < "$CSV")"
