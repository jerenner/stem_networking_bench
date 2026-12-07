#!/bin/bash
# Runs ON igx-daq2 (no sudo, starts/stops nothing). Sets  threshold: 0  in the bad_pixel_filter: block of the supervisor yaml
# (flag EVERY 0x7C word of the candidate channels; the YAML is only read when the container is restarted). Backup: .bak_thr0
F=$HOME/claude_work/run_supervisor_doeels
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
[ -f "$CFG" ] || { echo "CFG not found"; exit 1; }
grep -q "^bad_pixel_filter:" "$CFG" || { echo "no bad_pixel_filter block"; exit 1; }
BK="$CFG.bak_thr0"; [ -f "$BK" ] || cp -p "$CFG" "$BK"
python3 - "$CFG" <<'PYEOF'
import sys
p = sys.argv[1]
L = open(p).read().split('\n')
i = next(k for k, l in enumerate(L) if l.startswith('bad_pixel_filter:'))
j = i + 1
while j < len(L) and (L[j].startswith(' ') or L[j].strip() == ''):
    if L[j].strip() == '' and j + 1 < len(L) and L[j + 1] and not L[j + 1].startswith(' '):
        break
    j += 1
done = False
for k in range(i + 1, j):
    if L[k].strip().startswith('threshold:'):
        print('before:', L[k].strip()); L[k] = '  threshold: 0'; done = True; break
if not done:
    raise SystemExit('no threshold line in the bad_pixel_filter block; not guessing')
open(p, 'w').write('\n'.join(L))
PYEOF
echo "== diff (backup -> new), passwords hidden =="; diff <(grep -v -i password "$BK") <(grep -v -i password "$CFG")
echo "== bad_pixel_filter block now =="; sed -n '/^bad_pixel_filter:/,/^[a-z_]*:/p' "$CFG" | grep -v -i password | head -12
echo "DONE. Takes effect the next time the receiver container is (re)started (rx_stop_igxdaq2.bat + rx_start_igxdaq2.bat); the running receiver is unchanged."
