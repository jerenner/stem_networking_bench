@echo off
rem WRITES: power-cycles BOTH HTG boards via the NetBooter with a LONG off time (60 s; the GUI uses 10 s), then polls both boards'
rem slow control for 5 min (every 15 s) and logs when each answers. Purpose: slave did not boot after 10 s cycles (11-08).
rem Refuses to run if vivado.exe or hw_server.exe is running (an open JTAG session blocks flash boot).
rem Takes about 7 min; the output file appears only at the end.  -> netbooter_cycle60_results.txt
cd /d "%~dp0"
call :main > "%~dp0netbooter_cycle60_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% === start
tasklist /FI "IMAGENAME eq vivado.exe" 2>nul | find /I "vivado.exe" >nul && (echo ABORT: vivado.exe is running - close it first & exit /b)
tasklist /FI "IMAGENAME eq vivado_lab.exe" 2>nul | find /I "vivado_lab.exe" >nul && (echo ABORT: vivado_lab.exe is running - close it first & exit /b)
tasklist /FI "IMAGENAME eq hw_server.exe" 2>nul | find /I "hw_server.exe" >nul && (echo ABORT: hw_server.exe is running - stop it first & exit /b)
"%~dp0.venv\Scripts\python.exe" "%~dp0netbooter_ctl.py" status
echo === %date% %time% === cycling, off 60 s
"%~dp0.venv\Scripts\python.exe" "%~dp0netbooter_ctl.py" cycle --off-seconds 60
echo === %date% %time% === power is ON again (see lines above for errors); polling slow control
set /a n=0
:loop
set /a n+=1
echo --- poll %n% %date% %time%
ssh -o BatchMode=yes igx-daq2 python3 - 192.168.1.128 status < "%~dp0scripts\fpga\board_ctl.py" 2>&1 | findstr /C:"\"ok\": true" >nul && (echo master: ANSWERS) || (echo master: no answer)
ssh -o BatchMode=yes igx-daq python3 - 192.168.1.129 status < "%~dp0scripts\fpga\board_ctl.py" 2>&1 | findstr /C:"\"ok\": true" >nul && (echo slave: ANSWERS & goto done) || (echo slave: no answer)
if %n% GEQ 20 goto done
timeout /t 15 /nobreak >nul
goto loop
:done
echo === %date% %time% === end
exit /b
