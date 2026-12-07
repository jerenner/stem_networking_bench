#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes the burst-counter image the default receiver: run_supervisor_doeels tag stem_daqiri:bpfc -> stem_daqiri:bcnt
# (backup .bak_bpfc2). Shows how /data is mounted in the container (the counter file /data/.stem_burst_counter must live on the burst folder so it
# survives container restarts). Does not start or stop anything. Rollback = igx_rollback_bcnt.bat
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver/demo is still running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
echo "host $(hostname) $(date)"
sudo -n docker image inspect stem_daqiri:bcnt >/dev/null 2>&1 || echo "(cannot check that image stem_daqiri:bcnt exists without sudo; check the end of igx_bcnt_build output)"
n=$(grep -c "stem_daqiri:bpfc\b" "$F"); c=$(grep -c "stem_daqiri:bcnt" "$F")
echo "image tag occurrences: bpfc=$n bcnt=$c"
if [ "$c" -gt 0 ]; then echo "already using the bcnt image."
else
  [ "$n" -eq 1 ] || { echo "expected exactly one stem_daqiri:bpfc tag in $F, found $n; not guessing"; exit 1; }
  [ -f "$F.bak_bpfc2" ] || cp -p "$F" "$F.bak_bpfc2"
  sed -i 's/stem_daqiri:bpfc\b/stem_daqiri:bcnt/' "$F"
fi
echo "== diff run_supervisor_doeels (backup -> new) =="; diff "$F.bak_bpfc2" "$F" | grep -v -i password
echo "== mounts / burst dir in the run script (passwords hidden): the container's /data must be the burst folder =="
grep -v -i password "$F" | grep -n -E "BURST_DIR|:/data|/data" | head -12
echo "DEFAULT RECEIVER IS NOW stem_daqiri:bcnt. Start with rx_start_igxdaq2.bat. The first burst files should then be numbered above any existing ones; rx_numbers.bat style check: ls the burst folder."
