#!/bin/bash
# Clean stop (= Ctrl+C) of the receiver supervisor container on igx-daq2. Run on igx-daq2.
sudo -v || exit 1
L() { sudo docker ps --format '{{.ID}} {{.Image}}' | awk '$2 ~ /^stem_daqiri:/ {print $1}'; }   # any stem_daqiri:<tag> image
C=$(L)
if [ -n "$C" ]; then
  echo "stopping container $C (SIGINT)"
  sudo docker kill --signal=INT $C
  for i in 1 2 3 4 5 6 7 8 9 10; do
    sleep 2
    [ -z "$(L)" ] && break
  done
else
  echo "no supervisor container running"
fi
echo "--- after:"
ps -eo pid,etime,comm | grep stem_daqiri | grep -v grep || echo "no stem_daqiri processes"
ss -ltn | grep -E ':(5556|5557) ' || echo "ports 5556/5557 free"
