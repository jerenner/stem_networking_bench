@echo off
rem Makes the bad-pixel-filter v2 image (zero flagged samples after the dark subtraction + filtered BLR rows) the default receiver on igx-daq2:
rem run script tag stem_daqiri:bpf -> stem_daqiri:bpfc, supervisor yaml bad_pixel_filter gets filter_reference_rows+zero_flagged (backups kept).
rem No sudo needed, starts/stops nothing. The receiver must be STOPPED first (rx_stop_igxdaq2.bat). Then rx_start_igxdaq2.bat. Rollback: igx_rollback_bpfc.bat
cd /d "%~dp0"
call :main > "%~dp0igx_deploy_bpfc_results.txt" 2>&1
type "%~dp0igx_deploy_bpfc_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_deploy_bpfc_remote.sh"
exit /b
