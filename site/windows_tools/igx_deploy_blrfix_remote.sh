#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes the burst-counter image the default receiver: run_supervisor_doeels tag stem_daqiri:bcnt -> stem_daqiri:blrfix
# (backup .bak_bcnt2). Shows how /data is mounted in the container (the counter file /data/.stem_burst_counter must live on the burst folder so it
# survives container restarts). Does not start or stop anything. Rollback = igx_rollback_blrfix.bat
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver/demo is still running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
echo "host $(hostname) $(date)"
sudo -n docker image inspect stem_daqiri:blrfix >/dev/null 2>&1 || echo "(cannot check that image stem_daqiri:blrfix exists without sudo; check the end of igx_blrfix_build output)"
n=$(grep -c "stem_daqiri:bcnt\b" "$F"); c=$(grep -c "stem_daqiri:blrfix" "$F")
echo "image tag occurrences: bcnt=$n blrfix=$c"
if [ "$c" -gt 0 ]; then echo "already using the blrfix image."
else
  [ "$n" -eq 1 ] || { echo "expected exactly one stem_daqiri:bcnt tag in $F, found $n; not guessing"; exit 1; }
  [ -f "$F.bak_bcnt2" ] || cp -p "$F" "$F.bak_bcnt2"
  sed -i 's/stem_daqiri:bcnt\b/stem_daqiri:blrfix/' "$F"
fi
echo "== diff run_supervisor_doeels (backup -> new) =="; diff "$F.bak_bcnt2" "$F" | grep -v -i password
echo "== mounts / burst dir in the run script (passwords hidden): the container's /data must be the burst folder =="
grep -v -i password "$F" | grep -n -E "BURST_DIR|:/data|/data" | head -12
echo "DEFAULT RECEIVER IS NOW stem_daqiri:blrfix. Start with rx_start_igxdaq2.bat. The first burst files should then be numbered above any existing ones; rx_numbers.bat style check: ls the burst folder."
