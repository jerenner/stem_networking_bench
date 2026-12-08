@echo off
rem Installs the ZLP-gain instrument service (power-up ends with dsh gain 0 0 0 0 0 0 = HIGH; new operation camera.set_gain)
rem into the checkout on igx-daq2 that the supervisor container mounts. Backups *.bak_gain. No sudo; starts/stops nothing.
rem The new service runs after the next supervisor restart: rx_stop_igxdaq2.bat, then rx_start_igxdaq2.bat. -> igx_update_instrument_results.txt
cd /d "%~dp0"
call :main > "%~dp0igx_update_instrument_results.txt" 2>&1
type "%~dp0igx_update_instrument_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/instrument_incoming"
scp -o BatchMode=yes "%~dp0cpp_daqiri\instrument\doeels_instrument_service.py" "%~dp0cpp_daqiri\instrument\doeels_camera_head.py" igx-daq2:claude_work/instrument_incoming/
scp -o BatchMode=yes "%~dp0igx_update_instrument_remote.sh" igx-daq2:claude_work/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_update_instrument_remote.sh; bash ~/claude_work/igx_update_instrument_remote.sh"
exit /b
