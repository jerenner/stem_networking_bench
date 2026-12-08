#!/bin/bash
# Runs ON igx-daq2 (called by igx_blrfix_stage.bat). Private COPY of the currently deployed bcnt source tree + the 3 files of the BLR-window fix
# (claude/blr-rows-fix f111c3c: BLR baseline skips the pattern+meta rows). Running system and old staged trees are NOT touched. No sudo.
set -e
SRC=$HOME/claude_work/bcnt_src
DST=$HOME/claude_work/blrfix_src
IN=$HOME/claude_work/blrfix_incoming
echo "host $(hostname) $(date)"
echo "== 0. what arrived =="; ls -l "$IN" | awk '{print $5, $9}'
echo "== 1. incoming files must match the expected hashes (what the Mac built) =="
cd "$IN"
sha256sum -c - <<'EOF2'
54a8035a3f2a0bc1f664a0c0c17e0de88ed93d22de83186b6d92d0d19401ee19  stem_rx_main.cpp
165a0540019155d1bd660ce207391995168a596af89b94796af9d79ba047c876  stem_kernels.cu
b0ed4970f3be76bf250845bd6f2cbdd7577b89f2ecaef5f47f72f9894b0db255  stem_kernels.h
EOF2
echo "== 2. the staged bcnt tree must still be the base these changes were made on =="
cd "$SRC/cpp_daqiri"
sha256sum -c - <<'EOF2'
e98f4658c7b6971e427f58a289e03e1ce4c5a134c58e4abeb9b607cfbb0ee688  rx/stem_rx_main.cpp
de3396f6e1ada890c8f14cbef22966163db979abc4163d6bc60df2e617e7eb2c  common/stem_kernels.cu
bdf25ab58fd896037584de8a19ed963e511652a813c626451cef071afed0f1b0  common/stem_kernels.h
EOF2
df -h "$HOME" | tail -1
if [ -e "$DST" ]; then mv "$DST" "$DST.old_$(date +%Y%m%d_%H%M%S)"; echo "moved the previous $DST aside"; fi
echo "== 3. copy $SRC -> $DST and overlay =="
cp -a "$SRC" "$DST"
cp "$IN/stem_rx_main.cpp" "$DST/cpp_daqiri/rx/"
cp "$IN/stem_kernels.cu" "$IN/stem_kernels.h" "$DST/cpp_daqiri/common/"
echo "== 4. differences vs the bcnt tree (should be exactly these 3 files) =="
diff -rq "$SRC/cpp_daqiri" "$DST/cpp_daqiri" 2>&1 | head -20
echo "STAGING DONE: $DST"
