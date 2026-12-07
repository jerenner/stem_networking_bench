@echo off
rem READ-ONLY: map the dots of the newest dot_hunt run (CSV on igx-daq2) to half / link / ADC channel / sample position and look for structure
rem (same pixels in different bursts? one channel? one sample slot? several channels at one instant?).  Runs ON igx-daq2, takes about a minute.
rem Run dot_hunt.bat first.  -> dotmap_results.txt     (do not click inside the window while it runs)
cd /d "%~dp0"
call :main > "%~dp0dotmap_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes dot_map.py ramp_check.py dot_map_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/dot_map_run.sh"
exit /b
