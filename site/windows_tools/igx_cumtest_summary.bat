@echo off
rem READ-ONLY, no sudo: prints the throughput of the cumulative OFF/ON speed runs from the logs on igx-daq2. -> igx_cumtest_summary.txt
cd /d "%~dp0"
call :main > "%~dp0igx_cumtest_summary.txt" 2>&1
type "%~dp0igx_cumtest_summary.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_cumtest_summary_remote.sh"
exit /b
