@echo off
rem Sets apply_blr_correction: true in the receiver's supervisor YAML on igx-daq2 (takes effect at the next container restart; running receiver unchanged). No sudo. Backup kept; undo = igx_blr_off.bat
cd /d "%~dp0"
call :main > "%~dp0igx_blr_on_results.txt" 2>&1
type "%~dp0igx_blr_on_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_blr_on_remote.sh"
exit /b
