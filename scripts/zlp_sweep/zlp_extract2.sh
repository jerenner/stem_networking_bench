#!/bin/bash
# READ-ONLY (runs on igx-daq2): compact inventory of recent burst files + reduction of a list of rx<N> bursts -> ~/claude_work/zlp/zlp_data_new_rx<N>.npz
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
RX=${1:-0}; LIST=${2:-2-59,91-102}
echo "host $(hostname) $(date -u) UTC"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
mkdir -p ~/claude_work/zlp
echo "-- burst files changed in the last 48 h (time UTC, MB, name), compact:"
find "$BURSTS" -maxdepth 2 -name 'stem_burst_rx*_raw*.h5' -mmin -2880 -printf '%TY-%Tm-%Td %TH:%TM:%TS  %s  %f\n' 2>/dev/null | sort | awk '{printf "%s %s %6.0f MB %s\n",$1,substr($2,1,8),$3/1e6,$4}' | head -400
echo "-- all rx${RX} raw burst numbers present:"
ls "$BURSTS" | grep -o "stem_burst_rx${RX}_[0-9]*_raw.h5" | sed "s/stem_burst_rx${RX}_//; s/_raw.h5//" | sort -n | tr '\n' ' '; echo
"$PY" "$HERE/zlp_extract2.py" "$BURSTS" ~/claude_work/zlp/zlp_data_new_rx${RX}.npz $RX "$LIST"
ls -l ~/claude_work/zlp/zlp_data_new_rx${RX}.npz
