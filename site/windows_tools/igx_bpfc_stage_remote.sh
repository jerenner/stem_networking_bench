#!/bin/bash
# Runs ON igx-daq2 (called by igx_bpfc_stage.bat). Makes a private COPY of the staged cumulative tree and overlays the 5 receiver files
# of the bad-pixel-filter + zero-flagged/BLR-rows branch (d426c93). The running system, Josh's checkout and the old staged trees are NOT touched. No sudo.
set -e
SRC=$HOME/claude_work/cumulative_src
DST=$HOME/claude_work/bpfc_src
IN=$HOME/claude_work/bpfc_incoming
echo "host $(hostname) $(date)"
echo "== 0. what arrived (size, sha256) =="
ls -l "$IN" | awk '{print $5, $9}'
sha256sum "$IN"/stem_rx_main.cpp "$IN"/stem_kernels.cu "$IN"/stem_kernels.h
echo "(old bpf versions were: rx_main 23859bad..., kernels.cu 91983fae..., kernels.h 138021d3...)"
echo "line endings (CR count): rx_main $(tr -cd '\r' < "$IN"/stem_rx_main.cpp | wc -c), kernels.cu $(tr -cd '\r' < "$IN"/stem_kernels.cu | wc -c)"
echo "== 1. incoming files must match the expected hashes (what the Mac built) =="
cd "$IN"
sha256sum -c - <<'EOF2'
3b7b63b14a0367f7d66f0574b3a17b8eb4c3ca817011a58c25b388309ac69f83  stem_rx_main.cpp
a93d772061d3746513379b64d41229bb5356e18d18f394a7cb08d60f7fd97eb5  stem_aux_output.cpp
0ccd6d19d8b11ebeadadacca2fd64a89e94bda3e6ea2cab4f10db292c1876ce1  stem_aux_output.h
de3396f6e1ada890c8f14cbef22966163db979abc4163d6bc60df2e617e7eb2c  stem_kernels.cu
bdf25ab58fd896037584de8a19ed963e511652a813c626451cef071afed0f1b0  stem_kernels.h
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
