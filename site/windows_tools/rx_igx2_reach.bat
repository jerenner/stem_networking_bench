@echo off
rem READ-ONLY: runs ON igx-daq (192.168.111.11, the one that answers) and checks how far igx-daq2 (192.168.111.12) can be reached (ARP, ping, ports) -> rx_igx2_reach.txt
cd /d "%~dp0"
call :main > "%~dp0rx_igx2_reach.txt" 2>&1
type "%~dp0rx_igx2_reach.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq bash -s < "%~dp0rx_igx2_reach_remote.sh"
exit /b
