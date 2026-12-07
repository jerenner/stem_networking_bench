@echo off
rem READ-ONLY: what the newest dark on igx-daq2 records about how it was taken (filter, sensor map, tiles) + its quality. Output: dark_info_results.txt
cd /d "%~dp0"
call :main > "%~dp0dark_info_results.txt" 2>&1
type "%~dp0dark_info_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes dark_info.py igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "python3 ~/claude_work/pc_tools/dark_info.py"
exit /b
