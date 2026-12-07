@echo off
rem READ-ONLY: shows the newest burst files (number = the {capture} part of the name) and the persistent counter file on igx-daq2 -> rx_burst_numbers.txt
cd /d "%~dp0"
call :main > "%~dp0rx_burst_numbers.txt" 2>&1
type "%~dp0rx_burst_numbers.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "B=$HOME/jrenner/stem_daqiri_run/bursts; echo counter file:; ls -l $B/.stem_burst_counter; echo -n 'value (next free number): '; cat $B/.stem_burst_counter; echo; echo; echo '-- newest 16 burst files (bursts/ and bursts/raw/):'; ls -lt --time-style=long-iso $B/*.h5 $B/raw/*.h5 2>/dev/null | head -16 | awk '{print $6, $7, $5, $8}'; echo; echo '-- receiver log lines about existing files / counter:'; sudo -n docker logs --tail 400 $(sudo -n docker ps -q | head -1) 2>&1 | grep -i -E 'never overwriting|capture counter' | tail -5"
exit /b
