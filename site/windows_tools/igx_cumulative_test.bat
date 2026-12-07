@echo off
rem Tests the NEW image stem_daqiri:cumulative on igx-daq2 with the SYNTHETIC source (no NIC/FPGA needed):
rem   1. correctness of the cumulative product, restart without receiver restart, on/off toggle (self-checking)
rem   2. speed A/B at maximum rate, cumulative off vs on (+ GPU utilisation)
rem Needs the PRODUCTION receiver STOPPED first (rx_stop_igxdaq2.bat). INTERACTIVE: type the daquser sudo password here. Takes ~3 minutes.
rem Afterwards start production again with rx_start_igxdaq2.bat (it still runs the OLD image stem_daqiri:burst-zmq).
cd /d "%~dp0"
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/cumtest"
scp -o BatchMode=yes "%~dp0igx_cumulative_test_remote.sh" "%~dp0cum_check.py" igx-daq2:claude_work/cumtest/
ssh -t igx-daq2 "sed -i 's/\r$//' ~/claude_work/cumtest/igx_cumulative_test_remote.sh ~/claude_work/cumtest/cum_check.py; bash ~/claude_work/cumtest/igx_cumulative_test_remote.sh"
scp -o BatchMode=yes igx-daq2:claude_work/cumtest/latest.log "%~dp0igx_cumulative_test.txt"
call "%~dp0update_from_drive.bat"
