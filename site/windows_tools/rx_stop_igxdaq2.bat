@echo off
rem CLEAN stop of the supervisor on igx-daq2 (same as Ctrl+C in its terminal: SIGINT to the container).
rem Works for every stem_daqiri:<tag> image (burst-zmq, cumulative, bpf, bpfc). You type the daquser sudo password once (the prompt shows in this window). Stops the RECEIVER (any running acquisition ends).
cd /d "%~dp0"
echo This stops the receiver supervisor on igx-daq2. Close this window now if anyone is acquiring.
pause
ssh -t igx-daq2 "L() { sudo docker ps --format '{{.ID}} {{.Image}}' | awk '$2 ~ /^stem_daqiri:/ {print $1}'; }; C=$(L); if [ -z \"$C\" ]; then echo no supervisor container running; else echo stopping $C; sudo docker kill --signal=INT $C; for i in 1 2 3 4 5 6 7 8 9 10; do sleep 2; [ -z \"$(L)\" ] && break; done; fi; echo --- after:; ps -eo pid,etime,comm | grep -E 'stem_daqiri' | grep -v grep || echo no stem_daqiri processes; ss -ltn | grep -E ':(5556|5557) ' || echo ports 5556/5557 free"
pause
