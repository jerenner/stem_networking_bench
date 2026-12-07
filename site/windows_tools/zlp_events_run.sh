#!/bin/bash
# READ-ONLY (igx-daq2): zlp_events.py on the float bursts 133-136 of receiver 0 (dark_subtracted x2, dark_blr, corrected). Reads 8 GB: about 3-6 minutes.
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/zlp_events
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "host $(hostname) $(date)"
"$PY" -u "$HERE/zlp_events.py" "$BURSTS" ~/claude_work/zlp_events/zlp_events.npz "$@" || exit 1
cp ~/claude_work/zlp_events/zlp_events.npz ~/claude_work/zlp_events/zlp_events_data_results.txt
echo "-- finished $(date +%T)"
