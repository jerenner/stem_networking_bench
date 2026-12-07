@echo off
rem READ-ONLY: per-column noise of the DARK files (beam off) on igx-daq2: the morning dark (native column order, like bursts 131-137) and the newest dark.
rem Decides whether the high noise of display columns 64-95 in the ZLP bursts is beam shot noise or read noise. Output: dark_columns_results.txt and dark_columns_data_results.txt
cd /d "%~dp0"
call :main > "%~dp0dark_columns_results.txt" 2>&1
type "%~dp0dark_columns_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes dark_columns.py dark_columns_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/dark_columns_run.sh; bash ~/claude_work/pc_tools/dark_columns_run.sh"
scp -o BatchMode=yes igx-daq2:claude_work/dark_columns/dark_columns_data_results.txt "%~dp0dark_columns_data_results.txt"
exit /b
