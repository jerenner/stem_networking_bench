#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes the BAD-PIXEL-FILTER image the default receiver:
#  1. copies the candidate mask (made by igx_bpf_test) into the burst folder that the container sees as /data  (/data/darks/bad_pixel_mask_ch37.h5)
#  2. adds a top-level  bad_pixel_filter:  block to the supervisor config (filter DISABLED at start; you switch it on in the GUI)
#  3. in ~/claude_work/run_supervisor_doeels the image tag stem_daqiri:cumulative becomes stem_daqiri:bpf
# Backups are kept first (.bak_bpf / .bak_cumulative); rollback = igx_rollback_bpf.bat. Does not start or stop anything.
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
MASK_SRC=$HOME/claude_work/bpftest/mask_ch37.h5
[ -f "$MASK_SRC" ] || { echo "mask $MASK_SRC missing (igx_bpf_test.bat creates it)"; exit 1; }
mkdir -p "$BD/darks"
cp -p "$MASK_SRC" "$BD/darks/bad_pixel_mask_ch37.h5" && echo "mask copied -> $BD/darks/bad_pixel_mask_ch37.h5 ($(ls -l "$BD/darks/bad_pixel_mask_ch37.h5" | awk '{print $5}') bytes)"

BKY="$CFG.bak_bpf"
[ -f "$BKY" ] || cp -p "$CFG" "$BKY"
if grep -q "^bad_pixel_filter:" "$CFG"; then
  echo "config already has a bad_pixel_filter: block (left as is)"
else
  [ -n "$(tail -c1 "$CFG")" ] && echo >> "$CFG"
  cat >> "$CFG" <<'EOC'

# Bad-pixel ("quantized dot") filter on the RAW samples (channels 3/7 of the candidate mask). Disabled at start: enable it in the GUI
# (Runtime tab -> Bad-pixel filter) or with set_runtime bad_pixel_filter.enabled. mask_path = file inside the container (/data = BURST_DIR).
bad_pixel_filter:
  enabled: false
  mask_path: "/data/darks/bad_pixel_mask_ch37.h5"
  threshold: 64
  radius: 2
EOC
  echo "added the bad_pixel_filter: block to $CFG"
fi

n=$(grep -c "stem_daqiri:cumulative" "$F")
b=$(grep -c "stem_daqiri:bpf" "$F")
echo "image tag occurrences in run_supervisor_doeels: cumulative=$n bpf=$b"
if [ "$b" -gt 0 ] && [ "$n" -eq 0 ]; then echo "already using the bpf image."
else
  [ "$n" -eq 1 ] || { echo "expected exactly one cumulative tag in $F, found $n; not guessing"; exit 1; }
  BK="$F.bak_cumulative"
  [ -f "$BK" ] || cp -p "$F" "$BK"
  sed -i 's/stem_daqiri:cumulative/stem_daqiri:bpf/' "$F"
fi
echo "== diff run_supervisor_doeels (backup -> new) =="; diff "$F.bak_cumulative" "$F" | grep -v -i password
echo "== diff supervisor yaml (backup -> new), passwords hidden =="; diff <(grep -v -i password "$BKY") <(grep -v -i password "$CFG")
sudo -n true 2>/dev/null; sudo docker image inspect stem_daqiri:bpf >/dev/null 2>&1 && echo "image stem_daqiri:bpf present" || echo "(image presence not checked without sudo; it was built and tested earlier)"
echo "DEFAULT RECEIVER IS NOW stem_daqiri:bpf (filter present, DISABLED at start). Start with rx_start_igxdaq2.bat, then check rx_log.bat for 'loaded bad-pixel candidate mask'."
