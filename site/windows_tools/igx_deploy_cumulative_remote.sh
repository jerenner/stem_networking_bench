#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes the cumulative image the DEFAULT receiver: in ~/claude_work/run_supervisor_doeels the image tag
# stem_daqiri:burst-zmq becomes stem_daqiri:cumulative. Everything else (config, dark, mounts) is unchanged. The old script is saved
# first; rollback = igx_rollback_burstzmq.bat. The old image stem_daqiri:burst-zmq stays on disk. Does not start or stop anything.
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver/demo is still running (ports 5556/5557). Stop it first (igx_cumdemo_stop.bat or rx_stop_igxdaq2.bat)."; exit 1; fi
n=$(grep -c "stem_daqiri:burst-zmq" "$F")
c=$(grep -c "stem_daqiri:cumulative" "$F")
echo "occurrences: burst-zmq=$n cumulative=$c"
if [ "$c" -gt 0 ] && [ "$n" -eq 0 ]; then echo "already using the cumulative image."; exit 0; fi
[ "$n" -eq 1 ] || { echo "expected exactly one burst-zmq tag in $F, found $n; not guessing"; exit 1; }
BK="$F.bak_burstzmq"
[ -f "$BK" ] || cp -p "$F" "$BK"
sed -i 's/stem_daqiri:burst-zmq/stem_daqiri:cumulative/' "$F"
echo "== diff (backup -> new) =="; diff "$BK" "$F" | grep -v -i password
sudo -n true 2>/dev/null; sudo docker image inspect stem_daqiri:cumulative >/dev/null 2>&1 && echo "image present" || echo "(image presence not checked without sudo; it was built earlier)"
echo "DEFAULT RECEIVER IS NOW stem_daqiri:cumulative. Start with rx_start_igxdaq2.bat."
