@echo off
rem Makes the SENSOR-REMAP image the default receiver on igx-daq2 (run script tag stem_daqiri:blrfix -> stem_daqiri:remap, backup kept), copies the table file
rem sensor_remaps.json to the burst folder (/data/darks/ in the container) and adds a  sensor_remap:  block (map: none) to the supervisor yaml.
rem No sudo, starts/stops nothing. The receiver must be STOPPED first (rx_stop_igxdaq2.bat). Then rx_start_igxdaq2.bat. Rollback: igx_rollback_remap.bat
cd /d "%~dp0"
call :main > "%~dp0igx_deploy_remap_results.txt" 2>&1
type "%~dp0igx_deploy_remap_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_deploy_remap_remote.sh"
exit /b
