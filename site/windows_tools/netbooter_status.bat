@echo off
rem READ-ONLY: ask the NetBooter (192.168.111.231) for its outlet states. Switches nothing. Needs netbooter_setup.bat once. -> netbooter_status.txt
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" "%~dp0netbooter_ctl.py" status > "%~dp0netbooter_status.txt" 2>&1
type "%~dp0netbooter_status.txt"
call "%~dp0update_from_drive.bat"
exit /b
