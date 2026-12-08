#!/bin/bash
# Runs ON igx-daq2: installs the two instrument service files (ZLP gain, 2026-12-07) into the checkout the supervisor container
# mounts as /opt/doeels_bench (read from ~/claude_work/run_supervisor_doeels). Backups *.bak_gain (first install only).
# Starts/stops nothing: the new service runs after the next supervisor restart (rx_stop_igxdaq2.bat, rx_start_igxdaq2.bat).
set -u
IN=~/claude_work/instrument_incoming
RUN=~/claude_work/run_supervisor_doeels
echo "host $(hostname) $(date)"
# the mount is written -v "$BENCH:/opt/doeels_bench:ro" with BENCH=... set earlier in the same file
BENCH_LINE=$(grep -E '^[[:space:]]*(export[[:space:]]+)?BENCH=' "$RUN" 2>/dev/null | head -1 | sed -E 's/^[[:space:]]*(export[[:space:]]+)?//')
echo "BENCH line in $(basename "$RUN"): ${BENCH_LINE:-none}"
SRC=""
if [ -n "$BENCH_LINE" ]; then SRC=$(bash -c "$BENCH_LINE; printf '%s' \"\$BENCH\""); fi
if [ -z "$SRC" ] || [ ! -d "$SRC/cpp_daqiri/instrument" ]; then
  echo "could not find the mounted checkout in $RUN (looked for '<path>:/opt/doeels_bench'); nothing installed"
  grep -n "doeels_bench" "$RUN"
  exit 1
fi
DEST="$SRC/cpp_daqiri/instrument"
echo "checkout mounted by the supervisor: $SRC"
for f in doeels_instrument_service.py doeels_camera_head.py; do
  [ -f "$IN/$f" ] || { echo "missing $IN/$f; nothing installed"; exit 1; }
  sed -i 's/\r$//' "$IN/$f"
  python3 -m py_compile "$IN/$f" || { echo "$f does not compile; nothing installed"; exit 1; }
done
for f in doeels_instrument_service.py doeels_camera_head.py; do
  [ -f "$DEST/$f.bak_gain" ] || cp -p "$DEST/$f" "$DEST/$f.bak_gain"
  cp "$IN/$f" "$DEST/$f"
  chmod --reference="$DEST/$f.bak_gain" "$DEST/$f"
  echo "installed $f  (md5 $(md5sum < "$DEST/$f" | cut -c1-12), backup $f.bak_gain)"
done
grep -c "camera.set_gain" "$DEST/doeels_instrument_service.py" | sed 's/^/camera.set_gain mentions in the service: /'
grep -n "zlp_gain_words" "$SRC"/cpp_daqiri/*.yaml ~/claude_work/doeels_supervisor.yaml 2>/dev/null | grep -v -i password || echo "no zlp_gain_words in the YAML -> power-up default all 0 (HIGH)"
grep -n "adc_offset_card" "$SRC"/cpp_daqiri/*.yaml ~/claude_work/doeels_supervisor.yaml 2>/dev/null | grep -v -i password && echo "!! the YAML overrides adc_offset_card: it now needs 5 values (cards 1-5), tell Claude before restarting" || echo "no adc_offset_card in the YAML -> power-up default cards 1-4 1.150 V, card 5 1.300 V"
grep -n "adc offs" "$DEST/doeels_camera_head.py" | head -3
echo "NEXT: restart the supervisor (rx_stop_igxdaq2.bat, then rx_start_igxdaq2.bat) to run the new service."
echo "ROLLBACK: cp $DEST/<file>.bak_gain $DEST/<file> for both files, then restart the supervisor."
