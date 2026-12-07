#!/bin/bash
# READ-ONLY, no sudo: throughput lines of the cumulative on/off speed runs.
cd ~/claude_work/cumtest 2>/dev/null || { echo "no cumtest dir"; exit 1; }
for r in off on; do
  echo "=== perf_$r.log : last progress lines per receiver ==="
  grep "synthetic progress" perf_$r.log | tail -6
  echo "--- mean packet_Gbps / lag_ms over the last 20 progress lines per receiver ---"
  for rx in 0 1; do
    grep "synthetic progress rx=$rx " perf_$r.log | tail -20 | awk -v rx=$rx '{for(i=1;i<=NF;i++){if($i ~ /^packet_Gbps=/){split($i,a,"=");g+=a[2];n++} if($i ~ /^lag_ms=/){split($i,b,"=");l+=b[2]}}} END{if(n) printf "rx%s: %.1f Gbps, lag %.2f ms (n=%d)\n", rx, g/n, l/n, n}'
  done
  grep -i -E "buckets|incomplete|dropped|error" perf_$r.log | grep -v "^\[INFO\]" | tail -6
done
