@echo off
rem READ-ONLY: what receiver build/config/code is running on igx-daq2 (processes, git state + hashes of the receiver sources, run scripts, live get_state).
cd /d "%~dp0"
call :main > "%~dp0rx_whatsrunning.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0rx_whatsrunning_remote.sh"
exit /b
