@echo off
rem READ-ONLY: receiver state (burst stats, pid, last exit code) + processes + the supervisor's own console output on igx-daq2.
cd /d "%~dp0"
call :main > "%~dp0rx_align_diag.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
"%~dp0.venv\Scripts\python.exe" "%~dp0state_dump.py" tcp://192.168.111.12:5557 | findstr /v /c:"effective_config" /c:"pending_config"
echo.
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0align_diag_remote.sh"
exit /b
