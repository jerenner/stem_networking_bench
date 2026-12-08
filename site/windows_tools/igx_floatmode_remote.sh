#!/bin/bash
# Runs ON igx-daq2 (no sudo, starts/stops nothing). Argument: on | off.
#  on   sets  processor.always_float: true  and  burst_writer.any_stage: true  in the supervisor yaml (backup .bak_floatmode): the receiver then always runs the
#       float32 path with a zero-filled dark and BLR buffers, so dark subtraction / BLR / dark loading / burst stage (int16 vs float32 file) switch AT RUNTIME
#       (GUI Runtime tab -> Processing). Costs GPU memory (float32 slots) and one float pass per bucket. Needs the receiver image with this feature (stem_daqiri:remap or later).
#  off  restores the backup.
# Effective at the next container start (rx_stop_igxdaq2.bat + rx_start_igxdaq2.bat).
F=$HOME/claude_work/run_supervisor_doeels
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
[ -f "$CFG" ] || { echo "CFG not found"; exit 1; }
BK="$CFG.bak_floatmode"
case "$1" in
  on)
    grep -q "^processor:" "$CFG" || { echo "no processor: block in $CFG; not guessing"; exit 1; }
    grep -q "^burst_writer:" "$CFG" || { echo "no burst_writer: block in $CFG; not guessing"; exit 1; }
    [ -f "$BK" ] || cp -p "$CFG" "$BK"
    python3 - "$CFG" <<'PYEOF'
import sys
p = sys.argv[1]
L = open(p).read().split('\n')
def block_end(i):
    j = i + 1
    while j < len(L) and (L[j].startswith(' ') or L[j].strip() == '' or L[j].startswith('#')):
        if L[j].strip() == '' and j + 1 < len(L) and L[j + 1] and not L[j + 1].startswith(' ') and not L[j + 1].startswith('#'):
            break
        j += 1
    return j
def set_key(block, key):
    i = next(k for k, l in enumerate(L) if l.startswith(block + ':'))
    j = block_end(i)
    for k in range(i + 1, j):
        if L[k].strip().startswith(key + ':'):
            print(block, key, 'before:', L[k].strip()); L[k] = L[k].split(key + ':')[0] + key + ': true'; return
    L.insert(i + 1, '  ' + key + ': true'); print(block, key, 'added')
set_key('processor', 'always_float')
set_key('burst_writer', 'any_stage')
open(p, 'w').write('\n'.join(L))
PYEOF
    echo "== diff (backup -> new), passwords hidden =="; diff <(grep -v -i password "$BK") <(grep -v -i password "$CFG")
    echo "ENABLED: float mode (runtime dark/BLR/stage switching). Effective at the next container start." ;;
  off)
    [ -f "$BK" ] || { echo "no backup $BK"; exit 1; }
    cp -p "$BK" "$CFG" && echo "restored $CFG (float mode off from the next container start)" ;;
  *) echo "usage: $0 on|off"; exit 2 ;;
esac
