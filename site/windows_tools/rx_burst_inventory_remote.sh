#!/bin/bash
# Runs ON igx-daq2 (read-only). Inventory of burst files of the last 6 h grouped by stage, plus the align/dark captures and dark files.
B=$HOME/jrenner/stem_daqiri_run/bursts
echo "host $(hostname) $(date -u '+%F %T') UTC; counter (next free number): $(cat $B/.stem_burst_counter 2>/dev/null)"
echo
echo "-- burst files of the last 6 h by stage:  stage  number  receivers  time(UTC)"
find $B -maxdepth 3 -name 'stem_burst_rx*.h5' -mmin -360 -printf '%TY-%Tm-%Td_%TH:%TM %f\n' |
  sed -E 's/^(\S+) stem_burst_rx([0-9]+)_([0-9]+)_(.*)\.h5$/\4 \3 rx\2 \1/' | sort -k1,1 -k2,2n -k3,3 |
  awk '{k=$1" "$2; if(k!=p){ if(p!="") print p, r, t; p=k; r=$3; t=$4 } else r=r","$3 } END{ if(p!="") print p, r, t }'
echo
echo "-- align / dark capture files of the last 6 h:"
find $B -maxdepth 3 \( -name 'align_*' -o -name 'dark_*_rx*' \) -mmin -360 -printf '%TY-%Tm-%Td_%TH:%TM %P\n' | sort | tail -30
echo
echo "-- dark files (newest 8), time(UTC) size path:"
ls -lt --time-style=long-iso $B/darks/*.h5 2>/dev/null | head -8 | awk '{print $6,$7,$5,$8}'
