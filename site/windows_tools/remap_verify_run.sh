#!/bin/bash
# READ-ONLY (igx-daq2): remap_verify.py with the newest raw/raw_filtered burst files of both receivers taken under a sensor remap.
# Args (all optional): $1 = map name (default 10c-site1-H5), $2 = native dark file (default: the one named in the supervisor yaml processor.dark_frame_path, host path)
BURSTS=~/jrenner/stem_daqiri_run/bursts
HERE="$(cd "$(dirname "$0")" && pwd)"
MAP="${1:-10c-site1-H5}"
DARK="$2"
if [ -z "$DARK" ]; then DARK=$BURSTS/darks/dark_20261112_094546.h5; fi   # the morning dark (native order, built before the remap existed)
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "host $(hostname) $(date)"
[ -f "$DARK" ] || { echo "native dark $DARK not found"; exit 1; }
FILES=""
for rx in 0 1; do
  f=$(ls -t $BURSTS/stem_burst_rx${rx}_*_raw_filtered.h5 $BURSTS/stem_burst_rx${rx}_*_raw.h5 $BURSTS/darks/raw/dark_*_rx${rx}_*_raw*.h5 2>/dev/null | head -1)
  [ -n "$f" ] && FILES="$FILES $f"
done
[ -z "$FILES" ] && { echo "no raw/raw_filtered burst files found"; exit 1; }
echo "bursts:$FILES"
"$PY" -u "$HERE/remap_verify.py" $BURSTS/darks/sensor_remaps.json "$MAP" "$DARK" $FILES
echo "-- finished $(date +%T)"
