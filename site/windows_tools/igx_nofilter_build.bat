@echo off
rem STEP A, 2 of 3. Builds the NEW docker image stem_daqiri:nofilter on igx-daq2 from the staged copy (OFFLINE, same way as stem_daqiri:remap).
rem INTERACTIVE: you type the sudo password and YES in this window. The running receiver and the image stem_daqiri:remap are not touched.
rem Run igx_nofilter_stage.bat first. When it ends: press a key; the full log is ~/claude_work/nofilter_build.log on igx-daq2 (rx tools read it).
cd /d "%~dp0"
scp -o BatchMode=yes "%~dp0igx_nofilter_build_remote.sh" igx-daq2:claude_work/
ssh -t igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_nofilter_build_remote.sh; bash ~/claude_work/igx_nofilter_build_remote.sh"
ssh -o BatchMode=yes igx-daq2 "echo === build log tail; tail -n 40 ~/claude_work/nofilter_build.log" > "%~dp0igx_nofilter_build_results.txt" 2>&1
pause
call "%~dp0update_from_drive.bat"
