#!/bin/bash
# Runs ON igx-daq2 (no sudo). Restores the previous run_supervisor_doeels (old image stem_daqiri:burst-zmq). Does not start/stop anything.
F=$HOME/claude_work/run_supervisor_doeels; BK="$F.bak_burstzmq"
[ -f "$BK" ] || { echo "no backup $BK"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "Receiver still running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
cp -p "$BK" "$F" && echo "restored: $(grep -o 'stem_daqiri:[a-z-]*' "$F" | head -1) is the default again. Start with rx_start_igxdaq2.bat."
