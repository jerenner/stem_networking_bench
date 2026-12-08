#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes stem_daqiri:nofilter the default receiver: in ~/claude_work/run_supervisor_doeels the tag
# stem_daqiri:remap becomes stem_daqiri:nofilter (backup .bak_remap2). Refuses if the receiver runs, or if the base YAML or the saved settings
# still ask for the removed stage raw_filtered (the new receiver would refuse to start). The bad_pixel_filter: block in the YAML is ignored
# by the new receiver and left as is (the rollback image still reads it). Starts/stops nothing. Rollback: igx_rollback_nofilter.bat
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "The receiver is still running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
echo "host $(hostname) $(date)"
BD=$(grep -E '^BURST_DIR=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); BD=$(eval echo "$BD")
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
echo "BURST_DIR (mounted as /data): $BD"; echo "CFG (supervisor yaml): $CFG"
bad=0
for f in "$CFG" "$BD/.runtime_state.yaml"; do
  if [ -f "$f" ] && grep -n "raw_filtered" "$f" | grep -v -i password; then echo "  ^ raw_filtered in $f"; bad=1; fi
done
[ "$bad" -eq 0 ] || { echo "NOT deployed: change those stages to raw first (tell Claude)."; exit 1; }
echo "no raw_filtered in the YAML or the saved settings: OK"
n=$(grep -c "stem_daqiri:remap\b" "$F"); c=$(grep -c "stem_daqiri:nofilter" "$F")
echo "image tag occurrences in run_supervisor_doeels: remap=$n nofilter=$c"
if [ "$c" -gt 0 ]; then echo "already using the nofilter image."
else
  [ "$n" -eq 1 ] || { echo "expected exactly one stem_daqiri:remap tag in $F, found $n; not guessing"; exit 1; }
  [ -f "$F.bak_remap2" ] || cp -p "$F" "$F.bak_remap2"
  sed -i 's/stem_daqiri:remap\b/stem_daqiri:nofilter/' "$F"
fi
echo "== diff run_supervisor_doeels (backup -> new) =="; diff "$F.bak_remap2" "$F" | grep -v -i password
echo "DEFAULT RECEIVER IS NOW stem_daqiri:nofilter. Start with rx_start_igxdaq2.bat, then rx_log.bat / rx_state.bat."
