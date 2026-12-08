#!/bin/bash
# Runs ON igx-daq2 (called by igx_remap_stage.bat). Private COPY of the currently deployed blrfix source tree + the 8 files of the SENSOR REMAP + SUPERVISOR safety net
# (claude/demo-top-half: remap tables applied in the tile gather) + the table file. Running system and old staged trees are NOT touched. No sudo.
set -e
SRC=$HOME/claude_work/blrfix_src
DST=$HOME/claude_work/remap_src
IN=$HOME/claude_work/remap_incoming
echo "host $(hostname) $(date)"
echo "== 0. what arrived =="; ls -l "$IN" | awk '{print $5, $9}'
echo "== 1. incoming files must match the expected hashes (what the Mac built) =="
cd "$IN"
sha256sum -c - <<'EOF2'
d1311317605da50920578907addcf06e85775c844470af736c7b791c945d6f69  stem_rx_main.cpp
ec923f8835743b2e4d67ca67c4eb27d3a4956e3865133a0cf7bdbfcd97f54d93  stem_aux_output.cpp
18c2704d0095fcccb89b710a88bfad6a2574c8f0f5606c2f1fe3b6734b39bc96  stem_aux_output.h
3371dfc0eb9f20f942b68973d366180cf51c2682448bb84e969e1b70e5d9a179  stem_kernels.cu
0258caf7fb0edc6918f69566042e2fd76b4340762925c6f145849a4243132a9e  stem_kernels.h
72541ed8e478d34dd357e2f1428c35456ac2ba69b82b6251d2a1cc805ad4ebd7  stem_sensor_remap.h
592ee15c39db4b1e5dde23939c794c3bbec4b12218c08e7e483a2d3d2d9238f7  sensor_remaps.json
a3ee6f6be94d0f6ba49493bc3d12fa7f4a996bc1c986ce4ab4e1f66efedbf07a  stem_supervisor_main.cpp
aeb02c29004166df29e5db5c6bbb8b486e03d0dd10db5ca51f1f180ca390123c  stem_restart_guard.h
EOF2
echo "== 2. the staged blrfix tree must still be the base these changes were made on =="
cd "$SRC/cpp_daqiri"
sha256sum -c - <<'EOF2'
54a8035a3f2a0bc1f664a0c0c17e0de88ed93d22de83186b6d92d0d19401ee19  rx/stem_rx_main.cpp
ad7f884517dc2751844138e861d23a3a1dcdf9204ab49ff7a7b219c98fa13832  rx/stem_aux_output.cpp
c789962da4d884c357e5243fa6f4a4acec57e636664c7e9fdccbd70a159b9d7a  rx/stem_aux_output.h
165a0540019155d1bd660ce207391995168a596af89b94796af9d79ba047c876  common/stem_kernels.cu
b0ed4970f3be76bf250845bd6f2cbdd7577b89f2ecaef5f47f72f9894b0db255  common/stem_kernels.h
3c7d34098bbe76a6ef548d5e0181d9ba464cd7e8c93a7050716d72378a56671a  supervisor/stem_supervisor_main.cpp
EOF2
df -h "$HOME" | tail -1
if [ -e "$DST" ]; then mv "$DST" "$DST.old_$(date +%Y%m%d_%H%M%S)"; echo "moved the previous $DST aside"; fi
echo "== 3. copy $SRC -> $DST and overlay =="
cp -a "$SRC" "$DST"
cp "$IN/stem_rx_main.cpp" "$IN/stem_aux_output.cpp" "$IN/stem_aux_output.h" "$DST/cpp_daqiri/rx/"
cp "$IN/stem_kernels.cu" "$IN/stem_kernels.h" "$IN/stem_sensor_remap.h" "$DST/cpp_daqiri/common/"
cp "$IN/stem_supervisor_main.cpp" "$IN/stem_restart_guard.h" "$DST/cpp_daqiri/supervisor/"
echo "== 4. differences vs the blrfix tree (should be exactly these 8 files) =="
diff -rq "$SRC/cpp_daqiri" "$DST/cpp_daqiri" 2>&1 | head -20
echo "STAGING DONE: $DST   (sensor_remaps.json waits in $IN for igx_deploy_remap.bat)"
