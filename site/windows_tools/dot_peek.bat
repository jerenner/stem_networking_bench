@echo off
rem READ-ONLY: progress of a running dot_hunt on igx-daq2 (is dot_hunt.py running, how long, which files it listed, the report so far). -> dot_peek_results.txt
cd /d "%~dp0"
call :main > "%~dp0dot_peek_results.txt" 2>&1
type "%~dp0dot_peek_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "date; echo '-- running dot_hunt processes (pid, elapsed, cpu%%):'; ps -eo pid,etime,pcpu,args | grep '[d]ot_hunt.py' | cut -c1-160; echo '-- log so far (files listed, then one block per finished file):'; grep -E '^(host|  20|-- |/home|dots \(|single-frame|frames:)' ~/claude_work/ramp/last_dots.log 2>&1 | cut -c1-200 | tail -40"
exit /b
