@echo off
rem Makes the BAD-PIXEL-FILTER image the default receiver on igx-daq2: copies the candidate mask next to the darks, adds a bad_pixel_filter block (DISABLED
rem at start) to the supervisor config and switches the image tag stem_daqiri:cumulative -> stem_daqiri:bpf in ~/claude_work/run_supervisor_doeels (backups kept).
rem No sudo, starts/stops nothing. The receiver must be STOPPED. Then start production with rx_start_igxdaq2.bat. Rollback: igx_rollback_bpf.bat
cd /d "%~dp0"
call :main > "%~dp0igx_deploy_bpf_results.txt" 2>&1
type "%~dp0igx_deploy_bpf_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_deploy_bpf_remote.sh"
exit /b
