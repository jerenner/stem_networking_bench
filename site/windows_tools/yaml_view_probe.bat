@echo off
rem READ-ONLY: show the camera/jump-host part of the supervisor yaml on igx-daq2 (passwords hidden) and diffs against the backups.
cd /d "%~dp0"
call :main > "%~dp0rx_yaml_view.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0yaml_view_remote.sh"
exit /b
