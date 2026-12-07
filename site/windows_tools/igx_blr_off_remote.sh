#!/bin/bash
# Runs ON igx-daq2 (no sudo). Restores the supervisor yaml from the backup made by igx_blr_on (.bak_blron).
F=$HOME/claude_work/run_supervisor_doeels
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
[ -f "$CFG.bak_blron" ] || { echo "no backup $CFG.bak_blron"; exit 1; }
cp -p "$CFG.bak_blron" "$CFG" && echo "restored $CFG from the backup (BLR back to its previous YAML value)"
