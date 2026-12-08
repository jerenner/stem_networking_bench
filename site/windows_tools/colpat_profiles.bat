@echo off
rem READ-ONLY: column profiles per stage (rx0+rx1) and of the darks for the fixed-column-pattern study. Runs ON igx-daq2, ~5-10 min (reads ~15 GB).
rem Output: colpat_profiles_results.txt (summary) and colpat_data_results.txt (npz with all profiles). Do NOT click inside this window while it runs.
cd /d "%~dp0"
call :main > "%~dp0colpat_profiles_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes colpat_profiles.py colpat_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/colpat_run.sh; bash ~/claude_work/pc_tools/colpat_run.sh"
scp -o BatchMode=yes igx-daq2:claude_work/colpat/colpat_data_results.txt "%~dp0colpat_data_results.txt"
exit /b
