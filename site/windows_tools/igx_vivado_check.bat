@echo off
rem READ-ONLY, no sudo: can igx-daq2 / igx-daq run Vivado or hw_server, is a JTAG cable on USB? -> igx_vivado_results.txt (pushed to Drive).
cd /d "%~dp0"
call :main > "%~dp0igx_vivado_results.txt" 2>&1
type "%~dp0igx_vivado_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
echo ######## igx-daq2 ########
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_vivado_check_remote.sh"
echo.
echo ######## igx-daq ########
ssh -o BatchMode=yes igx-daq bash -s < "%~dp0igx_vivado_check_remote.sh"
exit /b
