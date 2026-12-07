@echo off
rem READ-ONLY: checks the bad-pixel filter v2 on a FLOAT burst (stage dark_subtracted): are the flagged samples exactly 0 and is the ch3/7 band gone?
rem BEFORE: beam off, filter ON, arm one 128-frame burst with stage dark_subtracted in the GUI and wait until it is written. Runs ON igx-daq2, ~2-3 min.
rem Output -> zero_<label>_results.txt. Do NOT click inside this window while it runs.
cd /d "%~dp0"
set LABEL=zero
set /p LABEL=Label for this analysis (Enter for zero): 
set MIN=30
set /p MIN=Use bursts written in the last how many minutes (Enter for 30): 
call :main > "%~dp0zero_%LABEL%_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zero_check.py zero_run.sh make_bad_pixel_mask.py igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/zero_run.sh; bash ~/claude_work/pc_tools/zero_run.sh %LABEL% %MIN%"
exit /b
