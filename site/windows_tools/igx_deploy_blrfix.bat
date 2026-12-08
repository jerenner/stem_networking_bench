@echo off
rem Makes the BURST-COUNTER image (monotonic shared {capture} numbering) the default receiver on igx-daq2: run script tag stem_daqiri:bcnt -> stem_daqiri:blrfix (backup kept).
rem No sudo, starts/stops nothing. The receiver must be STOPPED first (rx_stop_igxdaq2.bat). Then rx_start_igxdaq2.bat. Rollback: igx_rollback_blrfix.bat
cd /d "%~dp0"
call :main > "%~dp0igx_deploy_blrfix_results.txt" 2>&1
type "%~dp0igx_deploy_blrfix_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_deploy_blrfix_remote.sh"
exit /b
