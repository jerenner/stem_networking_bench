#!/bin/bash
# Runs ON igx-daq2 (called by igx_bcnt_stage.bat). Private COPY of the currently deployed bpfc source tree + the 4 files of the burst-counter
# branch (claude/burst-counter, monotonic shared {capture} numbering). The running system and the old staged trees are NOT touched. No sudo.
set -e
SRC=$HOME/claude_work/bpfc_src
DST=$HOME/claude_work/bcnt_src
IN=$HOME/claude_work/bcnt_incoming
echo "host $(hostname) $(date)"
echo "== 0. what arrived (size, sha256) =="
ls -l "$IN" | awk '{print $5, $9}'
echo "== 1. incoming files must match the expected hashes (what the Mac built) =="
cd "$IN"
sha256sum -c - <<'EOF2'
e98f4658c7b6971e427f58a289e03e1ce4c5a134c58e4abeb9b607cfbb0ee688  stem_rx_main.cpp
ad7f884517dc2751844138e861d23a3a1dcdf9204ab49ff7a7b219c98fa13832  stem_aux_output.cpp
c789962da4d884c357e5243fa6f4a4acec57e636664c7e9fdccbd70a159b9d7a  stem_aux_output.h
d2a7408bfc102ca90ed5ee9c4b88e01ad3236c99ef3328b8a2a1076d8bf6262f  stem_capture_counter.h
EOF2
echo "== 2. the staged bpfc tree must still be the base these changes were made on =="
cd "$SRC/cpp_daqiri"
sha256sum -c - <<'EOF2'
3b7b63b14a0367f7d66f0574b3a17b8eb4c3ca817011a58c25b388309ac69f83  rx/stem_rx_main.cpp
a93d772061d3746513379b64d41229bb5356e18d18f394a7cb08d60f7fd97eb5  rx/stem_aux_output.cpp
0ccd6d19d8b11ebeadadacca2fd64a89e94bda3e6ea2cab4f10db292c1876ce1  rx/stem_aux_output.h
EOF2
echo "== 3. disk =="
du -sh "$SRC" 2>/dev/null | tail -1; df -h "$HOME" | tail -1
if [ -e "$DST" ]; then mv "$DST" "$DST.old_$(date +%Y%m%d_%H%M%S)"; echo "moved the previous $DST aside"; fi
echo "== 4. copy $SRC -> $DST and overlay =="
cp -a "$SRC" "$DST"
cp "$IN/stem_rx_main.cpp" "$IN/stem_aux_output.cpp" "$IN/stem_aux_output.h" "$IN/stem_capture_counter.h" "$DST/cpp_daqiri/rx/"
echo "== 5. differences vs the bpfc tree (should be 3 changed files + the new header) =="
diff -rq "$SRC/cpp_daqiri" "$DST/cpp_daqiri" 2>&1 | head -20
echo "STAGING DONE: $DST"
