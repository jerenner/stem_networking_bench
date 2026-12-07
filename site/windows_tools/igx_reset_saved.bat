@echo off
rem Makes the NEXT container start ignore the saved settings (YAML defaults are used once; the marker is consumed): creates BURST_DIR/.runtime_state.yaml.fresh on igx-daq2. No sudo, starts/stops nothing.
cd /d "%~dp0"
call :main > "%~dp0igx_reset_saved_results.txt" 2>&1
type "%~dp0igx_reset_saved_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "bash -s reset" < "%~dp0igx_persist_remote.sh"
exit /b
