#!/bin/bash
# Runs ON igx-daq2 (no sudo). Rolls back igx_deploy_blrfix: run script back to stem_daqiri:bcnt (backup made at deploy time).
F=$HOME/claude_work/run_supervisor_doeels
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver is running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
[ -f "$F.bak_bcnt2" ] || { echo "no backup $F.bak_bcnt2"; exit 1; }
cp -p "$F.bak_bcnt2" "$F" && echo "restored $F (image tag back to: $(grep -o 'stem_daqiri:[a-z-]*' "$F" | head -1))"
echo "ROLLED BACK to stem_daqiri:bcnt. Start with rx_start_igxdaq2.bat."
