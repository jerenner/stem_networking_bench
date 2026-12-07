#!/bin/bash
# Runs ON igx-daq2 (no sudo). Rolls back igx_deploy_bpf: the run script goes back to stem_daqiri:cumulative and the supervisor yaml loses the
# bad_pixel_filter block (both restored from the backups made at deploy time). The mask file and the image stem_daqiri:bpf stay on disk.
F=$HOME/claude_work/run_supervisor_doeels
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver is running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
[ -f "$F.bak_cumulative" ] || { echo "no backup $F.bak_cumulative"; exit 1; }
cp -p "$F.bak_cumulative" "$F" && echo "restored $F (image tag back to: $(grep -o 'stem_daqiri:[a-z-]*' "$F" | head -1))"
if [ -f "$CFG.bak_bpf" ]; then cp -p "$CFG.bak_bpf" "$CFG" && echo "restored $CFG (without the bad_pixel_filter block)"; else echo "no yaml backup $CFG.bak_bpf (an unknown bad_pixel_filter key is ignored by the cumulative image anyway)"; fi
echo "ROLLED BACK to stem_daqiri:cumulative. Start with rx_start_igxdaq2.bat."
