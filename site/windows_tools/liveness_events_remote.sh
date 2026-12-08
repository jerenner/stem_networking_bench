#!/bin/bash
# READ-ONLY: verdict changes in the liveness log (field 2) for yesterday + today, then the last 3 lines.
D=~/claude_work/liveness
ls -la $D | tail -5
for f in $(ls $D/*.log | tail -2); do
  echo "=== $f ($(wc -l < $f) lines)"
  awk '{ if ($2 != prev) { print; prev = $2 } }' $f | cut -c1-400
  echo "--- last 3 lines"; tail -n 3 $f | cut -c1-600
done
