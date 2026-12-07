@echo off
rem READ-ONLY: listen ~2 min to the live receiver stream on igx-daq2 (port 5556, SUB only) and report per-bucket
rem received/expected packets + complete flag, per receiver. Sends nothing to the receiver. -> rx_bucket_check.txt
cd /d "%~dp0"
call :main > "%~dp0rx_bucket_check.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
"%~dp0.venv\Scripts\python.exe" "%~dp0bucket_check.py" tcp://192.168.111.12:5556 120
exit /b
