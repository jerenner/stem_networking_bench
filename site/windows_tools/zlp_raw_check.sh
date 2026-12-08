#!/bin/bash
# READ-ONLY (runs on igx-daq2): zlp_raw_check.py on the newest RAW bursts (both receivers), optional older captures, and the newest dark.
# usage: bash zlp_raw_check.sh [minutes] [extra capture numbers, comma separated]
MIN="${1:-15}"; EXTRA="${2:-}"
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
echo "host $(hostname) $(date)   raw bursts of the last $MIN min   extra captures: ${EXTRA:-none}"
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python ~/claude_work/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
mapfile -t FILES < <(find "$BURSTS" -maxdepth 1 -name 'stem_burst_rx*_raw.h5' -mmin -"$MIN" 2>/dev/null | sort | tail -4)
for n in ${EXTRA//,/ }; do for f in "$BURSTS"/stem_burst_rx*_"$n"_*.h5; do [ -f "$f" ] && FILES+=("$f"); done; done
[ ${#FILES[@]} -eq 0 ] && echo "no raw burst files newer than $MIN min (and no extra captures found)"
for f in "${FILES[@]}"; do ls -l --time-style=+%F_%T "$f" | awk '{print "  "$6"  "$5"  "$7}'; done
DARK=$(ls -t "$BURSTS"/darks/dark_*.h5 2>/dev/null | head -1)
echo "newest dark: ${DARK:-none}"
"$PY" -u "$HERE/zlp_raw_check.py" ${DARK:+--dark "$DARK"} "${FILES[@]}"
echo "-- finished $(date +%T)"
