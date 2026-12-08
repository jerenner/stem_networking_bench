@echo off
rem READ-ONLY: can igx-daq2 reach the camera head directly, and what jump host does the supervisor yaml use (passwords hidden)?
cd /d "%~dp0"
call :main > "%~dp0rx_camera_path.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0camera_path_remote.sh"
exit /b
