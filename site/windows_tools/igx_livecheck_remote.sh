#!/bin/bash
# READ-ONLY, no sudo: GPU load for 30 s + which receiver processes are running, for the live check of the cumulative receiver.
echo "host $(hostname) $(date)"
ps -eo pid,user,lstart,etimes,args | grep -E "stem_daqiri_(rx|supervisor)" | grep -v grep | cut -c1-170
echo "== GPU, 30 samples (1 s) =="
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 1 > /tmp/live_smi.csv 2>/dev/null & P=$!
sleep 31; kill $P 2>/dev/null
awk -F', ' 'NF==2 {u+=$1; m+=$2; n++; if($1>mx)mx=$1} END {if(n) printf "mean util %.1f %% (max %d %%), mean mem %.0f MiB over %d samples\n", u/n, mx, m/n, n; else print "no nvidia-smi samples"}' /tmp/live_smi.csv
