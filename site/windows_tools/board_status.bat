@echo off
rem READ-ONLY: status registers of both HTG boards + the liveness log tail. Writes nothing to the boards.
rem master (DNA ...35800585) = 192.168.1.128 via igx-daq2 ; slave (DNA ...4D108285) = 192.168.1.129 via igx-daq
cd /d "%~dp0"
call :main > "%~dp0board_status.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
echo --- MASTER 192.168.1.128 via igx-daq2: status ---
ssh -o BatchMode=yes igx-daq2 python3 - 192.168.1.128 status < "%~dp0scripts\fpga\board_ctl.py"
echo.
echo --- SLAVE 192.168.1.129 via igx-daq: status ---
ssh -o BatchMode=yes igx-daq python3 - 192.168.1.129 status < "%~dp0scripts\fpga\board_ctl.py"
echo.
echo --- liveness log tail (igx-daq2) ---
ssh -o BatchMode=yes igx-daq2 "tail -n 3 ~/claude_work/liveness/$(date +%%Y%%m%%d).log 2>&1"
exit /b
