@echo off
rem READ-ONLY analysis of the newest RAW burst of each receiver on igx-daq2 (where is zero-filled/missing data?).
rem First arm a RAW burst in the GUI (stage raw), wait until it is written, then double-click this. -> rx_burst_check.txt
rem Copies burst_check.py/.sh into ~/claude_work/pc_tools/ (new files only) and runs them. Takes ~1-2 min.
cd /d "%~dp0"
call :main > "%~dp0rx_burst_check.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes burst_check.py burst_check.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/burst_check.sh"
exit /b
