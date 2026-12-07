@echo off
rem READ-ONLY: what are the samples that are still bright on CORE channels 3/7 after the filter (columns, rows, frames, raw low bits)? Uses the newest dark_subtracted burst and the newest dark file.
rem Runs ON igx-daq2, ~3-5 min. Output -> resid_<label>_results.txt. Do NOT click inside this window while it runs.
cd /d "%~dp0"
set LABEL=resid
set /p LABEL=Label for this analysis (Enter for resid): 
set MIN=60
set /p MIN=Use bursts written in the last how many minutes (Enter for 60): 
call :main > "%~dp0resid_%LABEL%_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zero_residual.py resid_run.sh make_bad_pixel_mask.py igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/resid_run.sh; bash ~/claude_work/pc_tools/resid_run.sh %LABEL% %MIN%"
exit /b
