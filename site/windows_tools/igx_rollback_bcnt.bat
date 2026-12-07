@echo off
rem Rolls back igx_deploy_bcnt (back to the bcnt image). Receiver must be STOPPED first (rx_stop_igxdaq2.bat), then rx_start_igxdaq2.bat.
cd /d "%~dp0"
call :main > "%~dp0igx_rollback_bcnt_results.txt" 2>&1
type "%~dp0igx_rollback_bcnt_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_rollback_bcnt_remote.sh"
exit /b
