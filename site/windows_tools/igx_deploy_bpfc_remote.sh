#!/bin/bash
# Runs ON igx-daq2 (no sudo). Makes the bad-pixel-filter v2 image the default receiver:
#  1. run_supervisor_doeels: image tag stem_daqiri:bpf -> stem_daqiri:bpfc   (backup .bak_bpf2)
#  2. supervisor yaml, block bad_pixel_filter: adds  filter_reference_rows: true  and  zero_flagged: true  (backup .bak_bpfc)
# Does not start or stop anything. Rollback = igx_rollback_bpfc.bat
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
if ss -ltn | grep -qE ':(5556|5557) '; then echo "A receiver/demo is still running (ports 5556/5557). Stop it first (rx_stop_igxdaq2.bat)."; exit 1; fi
echo "host $(hostname) $(date)"
CFG=$(grep -E '^CFG=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); CFG=$(eval echo "$CFG")
[ -f "$CFG" ] || { echo "CFG $CFG not found"; exit 1; }
grep -q "^bad_pixel_filter:" "$CFG" || { echo "no bad_pixel_filter: block in $CFG (deploy the bpf image first: igx_deploy_bpf.bat); not guessing"; exit 1; }
sudo docker image inspect stem_daqiri:bpfc >/dev/null 2>&1 || echo "(cannot check that image stem_daqiri:bpfc exists without sudo; check the end of igx_bpfc_build output)"
BKY="$CFG.bak_bpfc"; [ -f "$BKY" ] || cp -p "$CFG" "$BKY"
python3 - "$CFG" <<'PYEOF'
import sys
p = sys.argv[1]
L = open(p).read().split('\n')
i = next(k for k, l in enumerate(L) if l.startswith('bad_pixel_filter:'))
j = i + 1
while j < len(L) and (L[j].startswith(' ') or L[j].strip() == '' or L[j].startswith('#')):
    if L[j].strip() == '' and j + 1 < len(L) and L[j + 1] and not L[j + 1].startswith(' '):
        break
    j += 1
block = L[i:j]
add = []
for key, val in (('filter_reference_rows', 'true'), ('zero_flagged', 'true')):
    if not any(l.strip().startswith(key + ':') for l in block):
        add.append(f'  {key}: {val}')
if add:
    last = max(k for k, l in enumerate(block) if l.startswith('  ') and l.strip())
    block = block[:last + 1] + add + block[last + 1:]
    L[i:j] = block
    open(p, 'w').write('\n'.join(L))
    print('added to the yaml block:', ', '.join(a.strip() for a in add))
else:
    print('yaml block already has both keys')
PYEOF
n=$(grep -c "stem_daqiri:bpf\b" "$F"); c=$(grep -c "stem_daqiri:bpfc" "$F")
echo "image tag occurrences: bpf=$n bpfc=$c"
if [ "$c" -gt 0 ]; then echo "already using the bpfc image."
else
  [ "$n" -eq 1 ] || { echo "expected exactly one stem_daqiri:bpf tag in $F, found $n; not guessing"; exit 1; }
  [ -f "$F.bak_bpf2" ] || cp -p "$F" "$F.bak_bpf2"
  sed -i 's/stem_daqiri:bpf\b/stem_daqiri:bpfc/' "$F"
fi
echo "== diff run_supervisor_doeels (backup -> new) =="; diff "$F.bak_bpf2" "$F" | grep -v -i password
echo "== diff supervisor yaml (backup -> new), passwords hidden =="; diff <(grep -v -i password "$BKY") <(grep -v -i password "$CFG")
echo "== the bad_pixel_filter block now =="; sed -n '/^bad_pixel_filter:/,/^[a-z_]*:/p' "$CFG" | grep -v -i password | head -20
echo "DEFAULT RECEIVER IS NOW stem_daqiri:bpfc. Start with rx_start_igxdaq2.bat, then rx_log.bat should show 'loaded bad-pixel candidate mask'."
