@echo off
rem Builds the NEW docker image stem_daqiri:remap (receiver with the SENSOR REMAP in the tile gather, on top of the blrfix image) on igx-daq2 from the staged
rem copy (OFFLINE build). INTERACTIVE: you type YES and the sudo password in this window. The running receiver and the images stem_daqiri:cumulative /
rem burst-zmq are not touched. Run igx_remap_stage.bat first (once).
cd /d "%~dp0"
scp -o BatchMode=yes "%~dp0igx_remap_build_remote.sh" igx-daq2:claude_work/
ssh -t igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_remap_build_remote.sh; bash ~/claude_work/igx_remap_build_remote.sh"
pause
