#!/bin/bash
# READ-ONLY (runs on igx-daq2): per-frame reduction of the ZLP block for a list of rx<N> bursts -> ~/claude_work/zlp/zlp_native2_rx<N>.npz
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
RX=${1:-0}; LIST=${2:-0-32}
echo "host $(hostname) $(date -u) UTC"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
mkdir -p ~/claude_work/zlp
echo "-- rx${RX} raw burst files (time UTC, MB, number) changed in the last 24 h:"
find "$BURSTS" -maxdepth 1 -name "stem_burst_rx${RX}_*_raw.h5" -mmin -1440 -printf '%TY-%Tm-%Td %TH:%TM:%TS %f\n' 2>/dev/null | sort | awk '{printf "%s %s %s\n",$1,substr($2,1,8),$3}' | sed "s/stem_burst_rx${RX}_//; s/_raw.h5//" | tr '\n' ';' | fold -w 160; echo
"$PY" "$HERE/zlp_native2.py" "$BURSTS" ~/claude_work/zlp/zlp_native2_rx${RX}.npz $RX "$LIST"
ls -l ~/claude_work/zlp/zlp_native2_rx${RX}.npz
