#!/bin/bash
# Runs ON igx-daq2 (called by igx_bpf_stage.bat). Makes a private COPY of the staged cumulative tree and overlays the 5 receiver files
# of the bad-pixel-filter branch. The running system, Josh's checkout and the old staged trees are NOT touched. No sudo.
set -e
SRC=$HOME/claude_work/cumulative_src
DST=$HOME/claude_work/bpf_src
IN=$HOME/claude_work/bpf_incoming
echo "host $(hostname) $(date)"
echo "== 1. incoming files must match the expected hashes (what the Mac built) =="
cd "$IN"
sha256sum -c - <<'EOF2'
23859badec799b695feed51a7aec7256824c3f18ed04d507ff7fa7c87120c98e  stem_rx_main.cpp
a93d772061d3746513379b64d41229bb5356e18d18f394a7cb08d60f7fd97eb5  stem_aux_output.cpp
0ccd6d19d8b11ebeadadacca2fd64a89e94bda3e6ea2cab4f10db292c1876ce1  stem_aux_output.h
91983fae2d167bac9e8fca8abf1ba79bc15bb5ac0463c3ade24aa9a489a5fcbc  stem_kernels.cu
138021d30f122e6203da9dddae2bfaa2957cd9f9a7e23dc2102e56f75635f77e  stem_kernels.h
EOF2
echo "== 2. the staged cumulative tree must still be the base these changes were made on =="
cd "$SRC/cpp_daqiri"
sha256sum -c - <<'EOF2'
82654f9fa2a13b281211642e1989387cd1aaf6f4737fefa6424faaca50a71c9c  rx/stem_rx_main.cpp
b1d7e1ed2d381fc1a7a6e7180afba429a4805a5455ac77c60fab3d852d476615  rx/stem_aux_output.cpp
fad267fd1b22d37990d1b3d2f019de941a13f5d0ff28cf9d75ab7189544844b1  rx/stem_aux_output.h
ecd154653135f4c8494685bb8efc4c37a31d4d410341f84c8a1e91768f2448b1  common/stem_kernels.cu
dd96e3351fa7bdc552944e8d9a7c53dbceb59b077aa3a59d27dd082f613c2b10  common/stem_kernels.h
EOF2
echo "== 3. disk =="
du -sh "$SRC" 2>/dev/null | tail -1; df -h "$HOME" | tail -1
if [ -e "$DST" ]; then mv "$DST" "$DST.old_$(date +%Y%m%d_%H%M%S)"; echo "moved the previous $DST aside"; fi
echo "== 4. copy $SRC -> $DST and overlay =="
cp -a "$SRC" "$DST"
cp "$IN/stem_rx_main.cpp" "$IN/stem_aux_output.cpp" "$IN/stem_aux_output.h" "$DST/cpp_daqiri/rx/"
cp "$IN/stem_kernels.cu" "$IN/stem_kernels.h" "$DST/cpp_daqiri/common/"
echo "== 5. differences vs the cumulative tree (should be exactly the 5 files) =="
diff -rq "$SRC/cpp_daqiri" "$DST/cpp_daqiri" 2>&1 | head -20
echo "STAGING DONE: $DST"
