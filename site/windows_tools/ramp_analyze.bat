@echo off
rem READ-ONLY analysis of the RAW bursts written on igx-daq2 in the last N minutes (you choose, default 10) with ramp_check.py (ADC ramp-test bit-error finder).
rem Runs ON igx-daq2 (the bursts are ~1 GB each, they are not copied); only the text report comes back. -> ramp_<label>_results.txt
rem Progress while it runs: double-click ramp_peek.bat in another window.
rem Label = what these bursts are, e.g. baseline or ramp (just a name for the output file and the CSV on igx-daq2).
cd /d "%~dp0"
set LABEL=ramp
set /p LABEL=Label for this analysis (Enter for ramp, or type baseline): 
set MIN=10
set /p MIN=Use bursts written in the last how many minutes (Enter for 10): 
call :main > "%~dp0ramp_%LABEL%_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes ramp_check.py ramp_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/ramp_run.sh %LABEL% %MIN%"
exit /b
