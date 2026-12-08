@echo off
rem READ-ONLY: igx-daq2 supervisor console history (why did the receiver restart?), routine DPDK lines filtered out.
cd /d "%~dp0"
call :main > "%~dp0rx_log.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0rx_log_remote.sh"
exit /b
