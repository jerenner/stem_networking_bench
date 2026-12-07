@echo off
rem READ-ONLY, no sudo: running receiver processes + 30 s GPU load on igx-daq2 -> igx_livecheck_results.txt (pushed to Drive).
cd /d "%~dp0"
call :main > "%~dp0igx_livecheck_results.txt" 2>&1
type "%~dp0igx_livecheck_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_livecheck_remote.sh"
exit /b
