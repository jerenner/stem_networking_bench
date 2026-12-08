@echo off
rem READ-ONLY: how many zero samples start each of the 8 newest burst files on igx-daq2 (all stages). -> rx_zero_prefix.txt
rem Copies zero_prefix.py/.sh into ~/claude_work/pc_tools/ and runs them. Takes ~1-2 min.
cd /d "%~dp0"
call :main > "%~dp0rx_zero_prefix.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zero_prefix.py zero_prefix.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zero_prefix.sh"
exit /b
