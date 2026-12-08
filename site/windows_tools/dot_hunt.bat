@echo off
rem READ-ONLY dot ("bit error") hunt in the RAW bursts written on igx-daq2 in the last N minutes: single-frame outliers vs each pixel's median,
rem their raw values (multiples of 128?), top/bottom half, column bands, which bits differ.  Use BEAM-OFF / dark-like bursts (real electrons also look like dots).
rem Runs ON igx-daq2 (bursts are ~1 GB, not copied); only the text report comes back -> dots_<label>_results.txt.  Takes ~1-2 min per file.
rem Do NOT click inside this window while it runs (selection mode freezes it).
cd /d "%~dp0"
set LABEL=dots
set /p LABEL=Label for this analysis (Enter for dots, e.g. dark_normal): 
set MIN=10
set /p MIN=Use bursts written in the last how many minutes (Enter for 10): 
set TH=64
set /p TH=Threshold in counts (Enter for 64, as in BitError.pdf): 
call :main > "%~dp0dots_%LABEL%_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes dot_hunt.py dot_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/dot_run.sh %LABEL% %MIN% %TH%"
exit /b
