@echo off
rem Builds the NEW docker image stem_daqiri:cumulative on igx-daq2 from the staged copy (OFFLINE build). INTERACTIVE: you type YES and the
rem sudo password in this window. The running receiver and image stem_daqiri:burst-zmq are not touched. Run igx_stage_cumulative.bat first (once).
cd /d "%~dp0"
scp -o BatchMode=yes "%~dp0igx_build_cumulative_remote.sh" igx-daq2:claude_work/
ssh -t igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_build_cumulative_remote.sh; bash ~/claude_work/igx_build_cumulative_remote.sh"
pause
