@echo off
rem Stops the SYNTHETIC demo receiver (container cumdemo) on igx-daq2. Type the daquser sudo password here.
rem Afterwards start production again with rx_start_igxdaq2.bat.
cd /d "%~dp0"
ssh -t igx-daq2 "sudo docker rm -f cumdemo; echo --- after:; ss -ltn | grep -E ':(5556|5557) ' || echo ports 5556/5557 free"
pause
