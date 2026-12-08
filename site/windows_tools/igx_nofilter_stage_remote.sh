#!/bin/bash
# Runs ON igx-daq2 (called by igx_nofilter_stage.bat). Private COPY of the deployed remap source tree (~/claude_work/remap_src) + the 6 receiver
# files of commit 8e988bb (software BitError/bad-pixel filter removed; the firmware char replace fixes the dots). Running system NOT touched. No sudo.
set -e
SRC=$HOME/claude_work/remap_src
DST=$HOME/claude_work/nofilter_src
IN=$HOME/claude_work/nofilter_incoming
echo "host $(hostname) $(date)"
echo "== 0. what arrived =="; ls -l "$IN" | awk '{print $5, $9}'
echo "== 1. incoming files must match the expected hashes (commit 8e988bb on the Mac) =="
cd "$IN"
sha256sum -c - <<'EOF2'
2b0af352f5283f675a5c0c19bccfa9c12108c13548e2b5a71bef6769fc9266e9  stem_rx_main.cpp
a042deb783a22b59b5902aeaf477bb24bdad6aa8afed0959a687d991c42a35fb  stem_aux_output.cpp
d00cdb77a8df635de1d3d274251b6ad14ca9b14b9bb34c33efcc0415b9216034  stem_aux_output.h
ddcc26ff8f84b2691c546a0a642b348fff7de96b5550092536d592b1fbf28093  stem_kernels.cu
9b5e0737ee87f7661852ff051d7a278cc79107780b604d94b248d925efe0e142  stem_kernels.h
2fb5265066df66a1ab8d9879b9a7b3952300b51ae45a1bd21bb4955491d97269  stem_supervisor_main.cpp
EOF2
echo "== 2. the staged remap tree must still be the base these changes were made on (= the running image) =="
cd "$SRC/cpp_daqiri"
sha256sum -c - <<'EOF2'
d1311317605da50920578907addcf06e85775c844470af736c7b791c945d6f69  rx/stem_rx_main.cpp
ec923f8835743b2e4d67ca67c4eb27d3a4956e3865133a0cf7bdbfcd97f54d93  rx/stem_aux_output.cpp
18c2704d0095fcccb89b710a88bfad6a2574c8f0f5606c2f1fe3b6734b39bc96  rx/stem_aux_output.h
3371dfc0eb9f20f942b68973d366180cf51c2682448bb84e969e1b70e5d9a179  common/stem_kernels.cu
0258caf7fb0edc6918f69566042e2fd76b4340762925c6f145849a4243132a9e  common/stem_kernels.h
a3ee6f6be94d0f6ba49493bc3d12fa7f4a996bc1c986ce4ab4e1f66efedbf07a  supervisor/stem_supervisor_main.cpp
EOF2
df -h "$HOME" | tail -1
if [ -e "$DST" ]; then mv "$DST" "$DST.old_$(date +%Y%m%d_%H%M%S)"; echo "moved the previous $DST aside"; fi
echo "== 3. copy $SRC -> $DST and overlay =="
cp -a "$SRC" "$DST"
cp "$IN/stem_rx_main.cpp" "$IN/stem_aux_output.cpp" "$IN/stem_aux_output.h" "$DST/cpp_daqiri/rx/"
cp "$IN/stem_kernels.cu" "$IN/stem_kernels.h" "$DST/cpp_daqiri/common/"
cp "$IN/stem_supervisor_main.cpp" "$DST/cpp_daqiri/supervisor/"
echo "== 4. differences vs the remap tree (should be exactly these 6 files) =="
diff -rq "$SRC/cpp_daqiri" "$DST/cpp_daqiri" 2>&1 | head -20
echo "STAGING DONE: $DST   next: igx_nofilter_build.bat"
