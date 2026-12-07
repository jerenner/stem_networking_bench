@echo off
rem READ-ONLY: progress of a running ramp analysis on igx-daq2 (what it is processing, how long, the log so far). -> ramp_peek_results.txt
cd /d "%~dp0"
call :main > "%~dp0ramp_peek_results.txt" 2>&1
type "%~dp0ramp_peek_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "date; echo '-- running ramp_check processes (pid, elapsed, cpu%%):'; ps -eo pid,etime,pcpu,args | grep '[r]amp_check' | cut -c1-200; echo '-- log so far:'; tail -n 40 ~/claude_work/ramp/last.log 2>&1 | cut -c1-220"
exit /b
