#!/bin/bash
# Runs ON igx-daq2 (no sudo). Installs the new take_dark_from_bursts.py (backup .bak_meta) and find_pattern_rows.py (backup .bak_remap) into the repo checkout the GUI uses.
set -e
DST=$HOME/claude_work/stem_networking_bench/scripts/dark/take_dark_from_bursts.py
SRC=$HOME/claude_work/dark_helper_incoming/take_dark_from_bursts.py
echo "host $(hostname) $(date)"
[ -f "$SRC" ] || { echo "missing $SRC"; exit 1; }
[ -f "$DST" ] || { echo "missing $DST (is the checkout elsewhere?)"; exit 1; }
[ -f "$DST.bak_meta" ] || cp -p "$DST" "$DST.bak_meta"
cp "$SRC" "$DST"
python3 -c "import ast,sys; ast.parse(open('$DST').read()); print('syntax ok')"
cd "$HOME/claude_work/stem_networking_bench" && python3 -m scripts.dark.take_dark_from_bursts --help | grep -c -- "--context" | sed 's/^/--context options in --help: /'
ADST=$HOME/claude_work/stem_networking_bench/scripts/align/find_pattern_rows.py
ASRC=$HOME/claude_work/dark_helper_incoming/find_pattern_rows.py
[ -f "$ASRC" ] || { echo "missing $ASRC"; exit 1; }
[ -f "$ADST" ] || { echo "missing $ADST"; exit 1; }
[ -f "$ADST.bak_remap" ] || cp -p "$ADST" "$ADST.bak_remap"
cp "$ASRC" "$ADST"
python3 -c "import ast; ast.parse(open('$ADST').read()); print('align script syntax ok')"
(cd "$HOME/claude_work/stem_networking_bench" && python3 scripts/align/find_pattern_rows.py --help | grep -c -- "--remap-tables" | sed 's/^/--remap-tables options in --help: /')
echo "installed $DST (backup $DST.bak_meta)"
echo "installed $ADST (backup $ADST.bak_remap)"
