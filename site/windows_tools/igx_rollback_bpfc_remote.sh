#!/bin/bash
# Runs ON igx-daq2 (no sudo). Rolls back igx_deploy_bpfc: run script back to stem_daqiri:bpf, yaml without the two new keys (backups made at deploy time).
F=$HOME/claude_work/run_supervisor_doeels
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver is running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
[ -f "$F.bak_bpf2" ] || { echo "no backup $F.bak_bpf2"; exit 1; }
cp -p "$F.bak_bpf2" "$F" && echo "restored $F (image tag back to: $(grep -o 'stem_daqiri:[a-z-]*' "$F" | head -1))"
if [ -f "$CFG.bak_bpfc" ]; then cp -p "$CFG.bak_bpfc" "$CFG" && echo "restored $CFG"; else echo "no yaml backup $CFG.bak_bpfc"; fi
echo "ROLLED BACK to stem_daqiri:bpf. Start with rx_start_igxdaq2.bat."
