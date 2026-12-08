@echo off
rem GUI demo with SYNTHETIC data: runs the NEW image's synthetic receiver on the real ports 5556/5557 of igx-daq2 (no NIC/FPGA).
rem Production receiver must be stopped first (rx_stop_igxdaq2.bat). INTERACTIVE: type the daquser sudo password here.
rem Then start the GUI (run_gui_daq.bat) and use the Cumulative tab. Stop with igx_cumdemo_stop.bat.
cd /d "%~dp0"
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/cumtest"
scp -o BatchMode=yes "%~dp0igx_cumdemo_start_remote.sh" igx-daq2:claude_work/cumtest/
ssh -t igx-daq2 "sed -i 's/\r$//' ~/claude_work/cumtest/igx_cumdemo_start_remote.sh; bash ~/claude_work/cumtest/igx_cumdemo_start_remote.sh"
pause
