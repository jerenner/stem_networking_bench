@echo off
rem READ-ONLY: loss per path (receiver 100GE port -> board 100GE port) on both IGXs. Master ports .16-.19, slave ports .20-.23.
cd /d "%~dp0"
call :main > "%~dp0rx_path_ping.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
for %%H in (igx-daq2 igx-daq) do (
  echo.
  ssh -o BatchMode=yes %%H bash -s < "%~dp0path_ping_remote.sh"
)
exit /b
