@echo off
rem Turns ON "keep my settings across container restarts": adds  -e STEM_DAQIRI_LAST_GOOD_CONFIG=/data/.runtime_state.yaml  to the docker run line of ~/claude_work/run_supervisor_doeels on igx-daq2
rem (needs the supervisor from the stem_daqiri:remap image or later). Backup .bak_persist. Starts/stops nothing; effective at the next container start (rx_stop_igxdaq2.bat + rx_start_igxdaq2.bat).
rem Undo: igx_persist_off.bat. Forget the saved settings once (start from the YAML defaults): igx_reset_saved.bat
cd /d "%~dp0"
call :main > "%~dp0igx_persist_on_results.txt" 2>&1
type "%~dp0igx_persist_on_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "bash -s on" < "%~dp0igx_persist_remote.sh"
exit /b
