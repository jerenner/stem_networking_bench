@echo off
rem Restores the receiver YAML from the backup made by igx_blr_on (takes effect at the next container restart). No sudo.
cd /d "%~dp0"
call :main > "%~dp0igx_blr_off_results.txt" 2>&1
type "%~dp0igx_blr_off_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_blr_off_remote.sh"
exit /b
