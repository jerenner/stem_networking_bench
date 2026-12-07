@echo off
rem READ-ONLY: is the pattern row one unbroken up-down square wave across the whole row in sensor order? (checks the sensor map and the alignment)
rem Prerequisite: Align frames done, then ONE raw (or raw_filtered) burst taken under the sensor map (Live controls: burst stage raw, 1 capture, Arm). Output: pattern_row_check_results.txt
cd /d "%~dp0"
call :main > "%~dp0pattern_row_check_results.txt" 2>&1
type "%~dp0pattern_row_check_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes pattern_row_check.py pattern_row_check_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/pattern_row_check_run.sh; bash ~/claude_work/pc_tools/pattern_row_check_run.sh"
exit /b
