#!/bin/bash
# READ-ONLY (igx-daq2): band_analyze.py on the newest raw_filtered burst (+ the newest plain raw burst for comparison) written in the last MINUTES.
# usage: bash band_run.sh <label> [minutes] [threshold]
LABEL="${1:-band}"; MIN="${2:-30}"; TH="${3:-64}"
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/ramp; exec > >(tee ~/claude_work/ramp/last_band.log) 2>&1
echo "host $(hostname) $(date)   label=$LABEL   files written in the last $MIN min   threshold=$TH"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
# default names: stem_burst_rx<N>_<capture>_<stage>.h5 (GUI template); GUI-made dark_*/align_* bursts are excluded. rx0 preferred (rx1 loses packets).
newest() { find "$BURSTS" -maxdepth 2 -name "$1" ! -name 'dark_*' ! -name 'align_*' -mmin -"$MIN" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2-; }
FIL=$(newest '*rx0_*_raw_filtered.h5'); [ -z "$FIL" ] && FIL=$(newest '*_raw_filtered.h5')
RAW=$(newest '*rx0_*_raw.h5');          [ -z "$RAW" ] && RAW=$(newest '*_raw.h5')
echo "raw_filtered burst: ${FIL:-NONE}"; echo "plain raw burst   : ${RAW:-NONE}"
[ -z "$FIL" ] && [ -z "$RAW" ] && { echo "no burst files newer than $MIN min in $BURSTS"; exit 0; }
# filtered first (the question), raw second (comparison table at the end)
"$PY" -u "$HERE/band_analyze.py" ${FIL:+"$FIL"} ${RAW:+"$RAW"} --thresh "$TH"
echo "-- finished $(date +%T)"
