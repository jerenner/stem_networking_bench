#!/bin/bash
# Runs ON igx-daq2 (no sudo, starts/stops nothing). Sets  apply_blr_correction: true  in the processor: block of the supervisor yaml so that a container
# restart comes back with BLR available (dark_blr bursts, corrected stage...). The YAML is only read when the container is (re)started. Backup: .bak_blron
# Undo: igx_blr_off.bat (restores the backup).
F=$HOME/claude_work/run_supervisor_doeels
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
[ -f "$CFG" ] || { echo "CFG not found"; exit 1; }
grep -q "^processor:" "$CFG" || { echo "no processor: block in $CFG; not guessing"; exit 1; }
BK="$CFG.bak_blron"; [ -f "$BK" ] || cp -p "$CFG" "$BK"
python3 - "$CFG" <<'PYEOF'
import sys
p = sys.argv[1]
L = open(p).read().split('\n')
i = next(k for k, l in enumerate(L) if l.startswith('processor:'))
j = i + 1
while j < len(L) and (L[j].startswith(' ') or L[j].strip() == '' or L[j].startswith('#')):
    if L[j].strip() == '' and j + 1 < len(L) and L[j + 1] and not L[j + 1].startswith(' ') and not L[j + 1].startswith('#'):
        break
    j += 1
for k in range(i + 1, j):
    if L[k].strip().startswith('apply_blr_correction:'):
        print('before:', L[k].strip()); L[k] = L[k].split('apply_blr_correction:')[0] + 'apply_blr_correction: true'; break
else:
    L.insert(i + 1, '  apply_blr_correction: true'); print('key was missing, added')
open(p, 'w').write('\n'.join(L))
PYEOF
echo "== diff (backup -> new), passwords hidden =="; diff <(grep -v -i password "$BK") <(grep -v -i password "$CFG")
echo "== processor block now (BLR keys) =="; sed -n '/^processor:/,/^[a-z_]*:/p' "$CFG" | grep -i -E "blr|dark|noop" | head -12
echo "DONE. Takes effect the next time the receiver container is (re)started (rx_stop_igxdaq2.bat + rx_start_igxdaq2.bat); the running receiver is unchanged."
