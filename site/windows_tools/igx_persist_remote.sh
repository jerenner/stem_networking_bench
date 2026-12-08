#!/bin/bash
# Runs ON igx-daq2 (no sudo). Argument: on | off | reset.
#  on    adds " -e STEM_DAQIRI_LAST_GOOD_CONFIG=/data/.runtime_state.yaml" right after "docker run" in run_supervisor_doeels (backup .bak_persist);
#        /data is the burst folder, so the saved settings survive container restarts (supervisor restores them at start; see README "saved settings").
#  off   restores the backup.
#  reset creates BURST_DIR/.runtime_state.yaml.fresh: the next container start ignores the saved settings once.
F=$HOME/claude_work/run_supervisor_doeels
[ -f "$F" ] || { echo "missing $F"; exit 1; }
BD=$(grep -E '^BURST_DIR=' "$F" | head -1 | cut -d= -f2- | tr -d '"'); BD=$(eval echo "$BD")
echo "host $(hostname) $(date); BURST_DIR=$BD"
case "$1" in
  on)
    if grep -q "STEM_DAQIRI_LAST_GOOD_CONFIG" "$F"; then echo "already enabled"; else
      n=$(grep -c "docker run" "$F"); [ "$n" -eq 1 ] || { echo "expected exactly one 'docker run' in $F, found $n; not guessing"; exit 1; }
      [ -f "$F.bak_persist" ] || cp -p "$F" "$F.bak_persist"
      sed -i 's#docker run#docker run -e STEM_DAQIRI_LAST_GOOD_CONFIG=/data/.runtime_state.yaml#' "$F"
    fi
    echo "== diff (backup -> new), passwords hidden =="; diff <(grep -v -i password "$F.bak_persist") <(grep -v -i password "$F")
    echo "ENABLED. Effective at the next container start (rx_stop_igxdaq2.bat + rx_start_igxdaq2.bat). The first start after that saves the settings once the receiver ran ~20 s." ;;
  off)
    [ -f "$F.bak_persist" ] || { echo "no backup $F.bak_persist"; exit 1; }
    cp -p "$F.bak_persist" "$F" && echo "restored $F (persistence off from the next container start)" ;;
  reset)
    touch "$BD/.runtime_state.yaml.fresh" && echo "created $BD/.runtime_state.yaml.fresh: the next container start uses the YAML defaults once"
    ls -la "$BD"/.runtime_state.yaml* 2>/dev/null ;;
  *) echo "usage: $0 on|off|reset"; exit 2 ;;
esac
