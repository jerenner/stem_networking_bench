#!/bin/bash
# Runs ON igx-daq2 in an interactive ssh (-t): builds the NEW docker image tag stem_daqiri:nofilter from the staged copy, OFFLINE, exactly like
# stem_daqiri:remap was built on 2026-11-12 (Dockerfile.daqiri.offline: no syntax line, runtime stage FROM stem_daqiri:burst-zmq + the new
# /opt/stem_daqiri). Running receiver and the images remap / burst-zmq are NOT touched.
set -e
SRC=$HOME/jrenner/holohub/applications/stem_networking_bench
DST=$HOME/claude_work/nofilter_src
cd "$DST"
[ -f "$SRC/run_build_docker" ] || { echo "run_build_docker not found in $SRC"; exit 1; }
grep -q "stem_daqiri:burst-zmq" "$SRC/run_build_docker" || { echo "tag stem_daqiri:burst-zmq not found in the script; not guessing."; exit 1; }
grep -q "Dockerfile.daqiri" "$SRC/run_build_docker" || { echo "Dockerfile.daqiri not found in the script; not guessing."; exit 1; }
python3 - <<'PYEOF'
s = open('Dockerfile.daqiri').read().splitlines(True)
if s and s[0].startswith('# syntax='):
    s = s[1:]
t = ''.join(s)
i = t.index('FROM ${DAQIRI_BASE} AS runtime')
j = t.index('ENV PATH=')
t = t[:i] + 'FROM stem_daqiri:burst-zmq AS runtime\n\nCOPY --from=stem-daqiri-build /opt/stem_daqiri /opt/stem_daqiri\n\n' + t[j:]
open('Dockerfile.daqiri.offline', 'w').write(t)
PYEOF
sed -e 's/stem_daqiri:burst-zmq/stem_daqiri:nofilter/g' -e 's/Dockerfile\.daqiri/Dockerfile.daqiri.offline/g' "$SRC/run_build_docker" > "$DST/run_build_nofilter"
echo "== what will run, in $DST =="; grep -v -i password "$DST/run_build_nofilter"
echo
sudo -v
echo "== stem_daqiri images now =="; sudo docker images 2>/dev/null | grep -E "REPOSITORY|stem_daqiri|daqiri-torch" || true
echo
read -r -p "Type YES to build the image stem_daqiri:nofilter now (takes a while): " ans
[ "$ans" = "YES" ] || { echo "cancelled"; exit 0; }
echo "build started $(date)"
set +e
bash "$DST/run_build_nofilter" > "$HOME/claude_work/nofilter_build.log" 2>&1
rc=$?
tail -n 60 "$HOME/claude_work/nofilter_build.log"
echo "build finished $(date) with exit code $rc; full log: $HOME/claude_work/nofilter_build.log"
sudo docker images 2>/dev/null | grep -E "REPOSITORY|stem_daqiri" || true
