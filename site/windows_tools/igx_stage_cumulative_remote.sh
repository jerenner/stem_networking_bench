#!/bin/bash
# Runs ON igx-daq2 (called by igx_stage_cumulative.bat). Makes a private COPY of Josh's checkout and overlays the 5 changed
# receiver files. Josh's checkout and the running system are NOT touched. No sudo.
set -e
SRC=$HOME/jrenner/holohub/applications/stem_networking_bench
DST=$HOME/claude_work/cumulative_src
IN=$HOME/claude_work/cumulative_incoming
echo "host $(hostname) $(date)"
echo "== 1. incoming files must match the expected hashes (what the Mac built) =="
cd "$IN"
sha256sum -c - <<'EOF'
82654f9fa2a13b281211642e1989387cd1aaf6f4737fefa6424faaca50a71c9c  stem_rx_main.cpp
b1d7e1ed2d381fc1a7a6e7180afba429a4805a5455ac77c60fab3d852d476615  stem_aux_output.cpp
fad267fd1b22d37990d1b3d2f019de941a13f5d0ff28cf9d75ab7189544844b1  stem_aux_output.h
ecd154653135f4c8494685bb8efc4c37a31d4d410341f84c8a1e91768f2448b1  stem_kernels.cu
dd96e3351fa7bdc552944e8d9a7c53dbceb59b077aa3a59d27dd082f613c2b10  stem_kernels.h
EOF
echo "== 2. Josh's checkout must still equal the base the changes were made on =="
cd "$SRC/cpp_daqiri"
sha256sum -c - <<'EOF'
a92f9f9a6f04c9b128c9b852b7b7506e621b4978a3aa3a7d0716f139d9b4eb8a  rx/stem_rx_main.cpp
b69c273ef5dbf4034dc1d3129f481338aa5e8dbc7a0dbc2d344c54897c1ca510  rx/stem_aux_output.cpp
15208a9e7091bd9f7fa14bb27657ad4edd17137c816ea41449c7762e44768938  rx/stem_aux_output.h
19959d4622c03475bced522b81aae26bbdd09a499a848f3d6acb0a46df237818  common/stem_kernels.cu
e1670892c0c9102adaa16c78d5fa2790160bade21001548d15375a4d8e50ef47  common/stem_kernels.h
EOF
echo "git: $(git -C "$SRC" log -1 --format='%h %ci')  tracked changes: $(git -C "$SRC" status --short | grep -v '^??' | wc -l)"
echo "== 3. disk =="
du -sh "$SRC" 2>/dev/null | tail -1; df -h "$HOME" | tail -1
if [ -e "$DST" ]; then mv "$DST" "$DST.old_$(date +%Y%m%d_%H%M%S)"; echo "moved the previous $DST aside"; fi
echo "== 4. copy checkout -> $DST and overlay =="
cp -a "$SRC" "$DST"
cp "$IN/stem_rx_main.cpp" "$IN/stem_aux_output.cpp" "$IN/stem_aux_output.h" "$DST/cpp_daqiri/rx/"
cp "$IN/stem_kernels.cu" "$IN/stem_kernels.h" "$DST/cpp_daqiri/common/"
echo "== 5. differences vs Josh's checkout (should be exactly the 5 files) =="
diff -rq "$SRC/cpp_daqiri" "$DST/cpp_daqiri" 2>&1 | head -20
echo "STAGING DONE: $DST"
