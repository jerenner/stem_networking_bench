@echo off
rem READ-ONLY: when did the boards change state (OK/STALL/NOREADOUT...) in the liveness log (igx-daq2), plus the board status registers
rem (0x042E = link error counters). Writes nothing to the boards. -> liveness_events_results.txt
cd /d "%~dp0"
call :main > "%~dp0liveness_events_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0liveness_events_remote.sh"
echo.
echo --- MASTER 192.168.1.128 via igx-daq2: status ---
ssh -o BatchMode=yes igx-daq2 python3 - 192.168.1.128 status < "%~dp0scripts\fpga\board_ctl.py"
echo.
echo --- SLAVE 192.168.1.129 via igx-daq: status ---
ssh -o BatchMode=yes igx-daq python3 - 192.168.1.129 status < "%~dp0scripts\fpga\board_ctl.py"
exit /b
