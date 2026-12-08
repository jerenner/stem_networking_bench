@echo off
rem Float mode off: processor.always_float + burst_writer.any_stage in the supervisor yaml of igx-daq2 (runtime dark/BLR/burst-stage switching, no restarts). See igx_floatmode_remote.sh.
rem Effective at the next container start (rx_stop_igxdaq2.bat + rx_start_igxdaq2.bat). Starts/stops nothing.
cd /d "%~dp0"
call :main > "%~dp0igx_floatmode_off_results.txt" 2>&1
type "%~dp0igx_floatmode_off_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "bash -s off" < "%~dp0igx_floatmode_remote.sh"
exit /b
