@echo off
rem ONE double-click: pull latest from Drive, run the network check, push the results back.
cd /d "%~dp0"
call "%~dp0update_from_drive.bat"
call "%~dp0net_check.bat"
call "%~dp0update_from_drive.bat"
echo.
echo === FINISHED. First line of net_results.txt (should be the time you started):
set /p X=<"%~dp0net_results.txt"
echo %X%
timeout /t 15
