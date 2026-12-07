@echo off
rem READ-ONLY: 30 s delta of the igx-daq2 Mellanox NIC counters (ethtool -S; discards / out_of_buffer / packets).
rem Run while the boards stream. Takes ~40 s. -> rx_nic_delta.txt
cd /d "%~dp0"
call :main > "%~dp0rx_nic_delta.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 python3 - < "%~dp0nic_delta_remote.py"
exit /b
