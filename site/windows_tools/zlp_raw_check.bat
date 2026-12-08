@echo off
rem READ-ONLY: are the ZLP pixels (columns 0-767) of the newest RAW bursts all zero, saturated or normal? Compares with CORE, prints per
rem 32-column group, and the region means of the newest dark. Runs ON igx-daq2 (bursts are not copied). Result: zlp_raw_check_results.txt
rem First take a RAW burst (Burst tab: stage raw, Arm). Optionally give older capture numbers to compare (e.g. 131 = ZLP beam burst of 11-12).
cd /d "%~dp0"
set MIN=15
set /p MIN=Use raw bursts written in the last how many minutes (Enter for 15): 
set EXTRA=
set /p EXTRA=Older capture numbers to compare, comma separated (Enter for none, e.g. 131): 
call :main > "%~dp0zlp_raw_check_results.txt" 2>&1
type "%~dp0zlp_raw_check_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_raw_check.py zlp_raw_check.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/zlp_raw_check.sh; bash ~/claude_work/pc_tools/zlp_raw_check.sh %MIN% %EXTRA%"
exit /b
