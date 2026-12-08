@echo off
rem READ-ONLY: receiver get_state (same request the GUI polls) from igx-daq2 -> rx_state.txt
cd /d "%~dp0"
call :main > "%~dp0rx_state.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
"%~dp0.venv\Scripts\python.exe" "%~dp0state_dump.py" tcp://192.168.111.12:5557
exit /b
