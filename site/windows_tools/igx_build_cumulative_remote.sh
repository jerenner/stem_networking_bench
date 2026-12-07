#!/bin/bash
# Runs ON igx-daq2 in an interactive ssh (-t): builds a NEW docker image tag stem_daqiri:cumulative from the staged copy,
# OFFLINE (this network has no internet/DNS). The running image stem_daqiri:burst-zmq and the running receiver are NOT touched.
# Offline changes, made only in the staged COPY (Dockerfile.daqiri.offline): (1) the "# syntax=docker/dockerfile:1" line is dropped
# (it makes docker fetch a frontend from docker.io); (2) the runtime stage starts FROM the existing stem_daqiri:burst-zmq and only
# gets the new /opt/stem_daqiri, so no apt/pip downloads are needed there. The build stage (apt libzmq3-dev etc.) must come from
# docker's build cache of the earlier build; if the cache was pruned the build fails at that step and we need another way.
set -e
SRC=$HOME/jrenner/holohub/applications/stem_networking_bench
DST=$HOME/claude_work/cumulative_src
cd "$DST"
[ -f "$SRC/run_build_docker" ] || { echo "run_build_docker not found in $SRC"; exit 1; }
echo "== original build script (Josh's) =="; grep -v -i password "$SRC/run_build_docker"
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
sed -e 's/stem_daqiri:burst-zmq/stem_daqiri:cumulative/g' -e 's/Dockerfile\.daqiri/Dockerfile.daqiri.offline/g' "$SRC/run_build_docker" > "$DST/run_build_cumulative"
echo; echo "== what will run, in $DST (new tag, offline Dockerfile) =="; grep -v -i password "$DST/run_build_cumulative"
echo; echo "== offline Dockerfile differs from the original by =="; diff Dockerfile.daqiri Dockerfile.daqiri.offline || true
echo
sudo -v
echo "== local images (the base daqiri-torch:local must be listed) =="; sudo docker images 2>/dev/null | head -20
echo "== build cache =="; sudo docker builder du 2>/dev/null | tail -5 || true
echo
read -r -p "Type YES to build the image stem_daqiri:cumulative now (takes a while): " ans
[ "$ans" = "YES" ] || { echo "cancelled"; exit 0; }
echo "build started $(date)"
bash "$DST/run_build_cumulative" 2>&1 | tee "$HOME/claude_work/cumulative_build.log" | tail -n 60 || true
echo "build finished $(date); full log: $HOME/claude_work/cumulative_build.log"
sudo docker images 2>/dev/null | grep -E "REPOSITORY|stem_daqiri" || true
