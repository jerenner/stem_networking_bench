#!/bin/bash
# READ-ONLY (igx-daq2): zero_residual.py on the newest dark_subtracted burst of rx0 + the newest dark_*.h5 in bursts/darks.
# usage: bash resid_run.sh <label> [minutes] [thresh]
LABEL="${1:-resid}"; MIN="${2:-60}"; TH="${3:-64}"
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/ramp; exec > >(tee ~/claude_work/ramp/last_resid.log) 2>&1
echo "host $(hostname) $(date)   label=$LABEL   burst written in the last $MIN min   thresh=$TH"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
newest() { find "$1" -maxdepth 2 -name "$2" ! -name 'align_*' -mmin -"$3" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-; }
B=$(newest "$BURSTS" '*rx0_*_dark_subtracted.h5' "$MIN"); [ -z "$B" ] && B=$(newest "$BURSTS" '*_dark_subtracted.h5' "$MIN")
D=$(find "$BURSTS/darks" -maxdepth 1 -name 'dark_*.h5' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-)
echo "burst: ${B:-NONE}"; echo "dark : ${D:-NONE} (newest dark file; check its time: $(ls -l --time-style=+%F_%T "$D" 2>/dev/null | awk '{print $6}'))"
[ -z "$B" ] || [ -z "$D" ] && { echo "missing burst or dark"; exit 0; }
"$PY" -u "$HERE/zero_residual.py" "$B" "$D" --thresh "$TH"
echo "-- finished $(date +%T)"
