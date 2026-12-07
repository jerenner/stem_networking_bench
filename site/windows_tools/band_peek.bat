@echo off
rem READ-ONLY: progress of band_analyze on igx-daq2 (which files, rows done so far). -> band_peek_results.txt
cd /d "%~dp0"
call :main > "%~dp0band_peek_results.txt" 2>&1
type "%~dp0band_peek_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "date; ps -eo pid,etime,pcpu,args | grep '[b]and_analyze.py' | cut -c1-160; head -5 ~/claude_work/ramp/last_band.log; tail -3 ~/claude_work/ramp/last_band.log"
exit /b
