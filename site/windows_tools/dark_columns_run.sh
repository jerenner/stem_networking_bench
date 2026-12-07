#!/bin/bash
# READ-ONLY (igx-daq2): dark_columns.py on the MORNING dark (native column order, like the bursts 131-137) and on the newest dark (sensor order).
D=~/jrenner/stem_daqiri_run/bursts/darks
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p ~/claude_work/dark_columns
PY=""
for c in python3 ~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python /usr/bin/python3; do
  if "$c" -c "import numpy, h5py" 2>/dev/null; then PY="$c"; break; fi
done
[ -z "$PY" ] && { echo "no python with numpy+h5py found"; exit 1; }
echo "host $(hostname) $(date)"
MORNING=$D/dark_20261112_094546.h5
NEWEST=$(ls -t $D/dark_*.h5 | head -1)
"$PY" "$HERE/dark_columns.py" "$MORNING" ~/claude_work/dark_columns/morning.npz || exit 1
echo
"$PY" "$HERE/dark_columns.py" "$NEWEST" ~/claude_work/dark_columns/newest.npz || exit 1
cd ~/claude_work/dark_columns && "$PY" - <<'PYEOF'
import numpy as np, io
a = np.load("morning.npz"); b = np.load("newest.npz")
buf = io.BytesIO()
np.savez_compressed(buf, morning_sig=a["sig_col"], morning_mean=a["mean_col"], newest_sig=b["sig_col"], newest_mean=b["mean_col"],
                    morning_pres=a["pres_col"], newest_pres=b["pres_col"])
open("dark_columns_data_results.txt", "wb").write(buf.getvalue())
PYEOF
echo "-- finished $(date +%T)"
