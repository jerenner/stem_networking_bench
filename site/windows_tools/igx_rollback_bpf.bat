@echo off
rem Rolls the receiver on igx-daq2 back to the CUMULATIVE image (stem_daqiri:cumulative) and removes the bad_pixel_filter block from the supervisor config.
rem No sudo, starts/stops nothing. The receiver must be STOPPED (rx_stop_igxdaq2.bat). Then start with rx_start_igxdaq2.bat.
cd /d "%~dp0"
call :main > "%~dp0igx_rollback_bpf_results.txt" 2>&1
type "%~dp0igx_rollback_bpf_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_rollback_bpf_remote.sh"
exit /b
