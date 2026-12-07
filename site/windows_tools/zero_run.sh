#!/bin/bash
# READ-ONLY (igx-daq2): zero_check.py on the newest FLOAT burst (dark_subtracted preferred) of rx0 written in the last MINUTES.
# usage: bash zero_run.sh <label> [minutes]
LABEL="${1:-zero}"; MIN="${2:-30}"
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/ramp; exec > >(tee ~/claude_work/ramp/last_zero.log) 2>&1
echo "host $(hostname) $(date)   label=$LABEL   files written in the last $MIN min"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
newest() { find "$BURSTS" -maxdepth 2 -name "$1" ! -name 'dark_*' ! -name 'align_*' -mmin -"$MIN" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-; }
F=$(newest '*rx0_*_dark_subtracted.h5'); [ -z "$F" ] && F=$(newest '*_dark_subtracted.h5')
[ -z "$F" ] && F=$(newest '*rx0_*_corrected.h5')
echo "float burst: ${F:-NONE}"
[ -z "$F" ] && { echo "no dark_subtracted/corrected burst newer than $MIN min in $BURSTS"; exit 0; }
"$PY" -u "$HERE/zero_check.py" "$F"
echo "-- finished $(date +%T)"
