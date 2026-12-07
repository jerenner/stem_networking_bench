#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes the SENSOR-REMAP image the default receiver:
#  1. copies ~/claude_work/remap_incoming/sensor_remaps.json (staged by igx_remap_stage.bat) to BURST_DIR/darks/ (= /data/darks/ in the container)
#  2. adds a top-level  sensor_remap:  block to the supervisor yaml, map "none" (the receiver behaves as before; choose the map in the GUI
#     Apply on restart tab -> Sensor map; to make a map the start-up default edit  map:  there)
#  3. in ~/claude_work/run_supervisor_doeels the image tag stem_daqiri:blrfix becomes stem_daqiri:remap
# Backups first (.bak_remap / .bak_blrfix2); rollback = igx_rollback_remap.bat. Does not start or stop anything.
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver/demo is still running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
echo "host $(hostname) $(date)"
BD=$(grep -E '^BURST_DIR=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); BD=$(eval echo "$BD")
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
echo "BURST_DIR (mounted as /data): $BD"; echo "CFG (supervisor yaml): $CFG"
[ -d "$BD" ] || { echo "BURST_DIR not found"; exit 1; }
[ -f "$CFG" ] || { echo "CFG not found"; exit 1; }
grep -q "^instrument:" "$CFG" || { echo "$CFG does not look like the supervisor config (no instrument: block); not guessing"; exit 1; }
SRC=$HOME/claude_work/remap_incoming/sensor_remaps.json
[ -f "$SRC" ] || { echo "$SRC missing (run igx_remap_stage.bat)"; exit 1; }
echo "592ee15c39db4b1e5dde23939c794c3bbec4b12218c08e7e483a2d3d2d9238f7  $SRC" | sha256sum -c - || exit 1
mkdir -p "$BD/darks"
cp -p "$SRC" "$BD/darks/sensor_remaps.json" && echo "tables copied -> $BD/darks/sensor_remaps.json"

BKY="$CFG.bak_remap"
[ -f "$BKY" ] || cp -p "$CFG" "$BKY"
if grep -q "^sensor_remap:" "$CFG"; then
  echo "config already has a sensor_remap: block (left as is)"
else
  [ -n "$(tail -c1 "$CFG")" ] && echo >> "$CFG"
  cat >> "$CFG" <<'EOC'

# Sensor remap: the RECEIVER puts the pixels into sensor order in the tile gather (before dark/BLR/filter). map: none | 10c-site1-H5 (installation
# site) | 10c (LBNL). Changeable in the GUI (Apply on restart tab -> Sensor map). A dark must be taken with the same map. file = tables inside the container.
sensor_remap:
  map: none
  file: "/data/darks/sensor_remaps.json"
  masks_native: true
EOC
  echo "added the sensor_remap: block to $CFG"
fi

n=$(grep -c "stem_daqiri:blrfix\b" "$F"); c=$(grep -c "stem_daqiri:remap" "$F")
echo "image tag occurrences in run_supervisor_doeels: blrfix=$n remap=$c"
if [ "$c" -gt 0 ]; then echo "already using the remap image."
else
  [ "$n" -eq 1 ] || { echo "expected exactly one stem_daqiri:blrfix tag in $F, found $n; not guessing"; exit 1; }
  [ -f "$F.bak_blrfix2" ] || cp -p "$F" "$F.bak_blrfix2"
  sed -i 's/stem_daqiri:blrfix\b/stem_daqiri:remap/' "$F"
fi
echo "== diff run_supervisor_doeels (backup -> new) =="; diff "$F.bak_blrfix2" "$F" | grep -v -i password
echo "== diff supervisor yaml (backup -> new), passwords hidden =="; diff <(grep -v -i password "$BKY") <(grep -v -i password "$CFG")
sudo -n docker image inspect stem_daqiri:remap >/dev/null 2>&1 && echo "image stem_daqiri:remap present" || echo "(image presence not checked without sudo; check the end of igx_remap_build output)"
echo "DEFAULT RECEIVER IS NOW stem_daqiri:remap (map none at start). Start with rx_start_igxdaq2.bat; rx_log.bat should show the receiver start without errors; the state then lists the available maps."
