@echo off
rem READ-ONLY: inventory of today's burst files on igx-daq2 grouped by stage (number, receiver, time) plus the dark files -> rx_burst_inventory.txt
cd /d "%~dp0"
call :main > "%~dp0rx_burst_inventory.txt" 2>&1
type "%~dp0rx_burst_inventory.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0rx_burst_inventory_remote.sh"
exit /b
