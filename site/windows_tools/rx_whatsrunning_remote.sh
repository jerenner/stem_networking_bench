#!/bin/bash
# READ-ONLY. Run on igx-daq2 via: ssh igx-daq2 bash -s < rx_whatsrunning_remote.sh
# Captures what receiver code/config is actually running so we update the right code base. No sudo, nothing changed.
echo "host $(hostname)  $(date)  (UTC $(date -u +%H:%M:%S))"
echo
echo "== running stem_daqiri processes (container processes are visible to ps) =="
ps -eo pid,user,lstart,etimes,args | grep -E "stem_daqiri|run_supervisor|docker run" | grep -v grep | grep -v -i password | cut -c1-260
echo
SRC=~/jrenner/holohub/applications/stem_networking_bench
echo "== source checkout $SRC =="
cd "$SRC" 2>/dev/null && {
  git rev-parse --abbrev-ref HEAD; git log -3 --format='%h %ci %an  %s' ; echo "-- remote:"; git remote -v | head -2
  echo "-- status (modified/untracked, first 30):"; git status --short | head -30
  echo "-- submodule:"; git submodule status 2>/dev/null | head -3
  echo "-- sha256 of the receiver sources (compare with the Mac copy):"
  for f in cpp_daqiri/rx/stem_rx_main.cpp cpp_daqiri/rx/stem_aux_output.cpp cpp_daqiri/rx/stem_aux_output.h cpp_daqiri/rx/stem_control_server.cpp \
           cpp_daqiri/common/stem_kernels.cu cpp_daqiri/common/stem_kernels.h cpp_daqiri/gui/stem_daq_gui.py cpp_daqiri/dm_ext/stem_stream_protocol.py; do
    [ -f "$f" ] && sha256sum "$f" || echo "missing $f"
  done
  echo "-- file times:"; ls -l --time-style=long-iso cpp_daqiri/rx/stem_rx_main.cpp cpp_daqiri/rx/stem_aux_output.cpp 2>&1
}
echo
echo "== run dir ~/jrenner/stem_daqiri_run =="
ls -l --time-style=long-iso ~/jrenner/stem_daqiri_run 2>&1 | grep -v -i password | head -40
echo "-- run scripts (password lines removed):"
for f in ~/jrenner/stem_daqiri_run/run_supervisor ~/jrenner/stem_daqiri_run/run_build_docker; do echo "# $f"; grep -v -i password "$f" 2>&1 | head -25; done
echo
echo "== other clones =="
for d in ~/claude_work/stem_networking_bench ~/jrenner/stem_networking_bench; do
  [ -d "$d/.git" ] && { echo "# $d"; git -C "$d" log -1 --format='%h %ci %s'; git -C "$d" status --short | head -5; }
done
echo
echo "== live receiver state via control port 5557 (get_state) =="
PY=~/jrenner/stem_networking_bench/cpp_daqiri/gui/.venv/bin/python; [ -x "$PY" ] || PY=python3
$PY - <<'PYEOF' 2>&1 | head -60
import json, sys
try:
    import zmq
except Exception as e:
    print("pyzmq missing:", e); sys.exit()
ctx = zmq.Context(); s = ctx.socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 5000); s.setsockopt(zmq.LINGER, 0)
s.connect("tcp://127.0.0.1:5557")
s.send_json({"command": "get_state"})
try:
    st = s.recv_json()
except Exception as e:
    print("no reply on 5557:", e); sys.exit()
st.pop("effective_config", None); st.pop("pending_config", None)
t = st.get("thinned_stream", {})
print("top-level keys:", sorted(st.keys()))
print("thinned_stream keys:", sorted(t.keys()))
for k in ("processing_stage", "publishing", "total_refresh_hz", "include_representative_frame", "include_bucket_sum", "include_cumulative", "accumulation_epoch"):
    print(" ", k, "=", t.get(k, "<absent>"))
print("=> cumulative capability present in the RUNNING receiver:", "include_cumulative" in t)
PYEOF
