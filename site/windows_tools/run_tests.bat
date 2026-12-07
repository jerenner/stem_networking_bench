@echo off
cd /d "%~dp0"
call :main > "%~dp0results.txt" 2>&1
type "%~dp0results.txt"
timeout /t 5
exit /b

:main
echo === %date% %time% ===
cd /d "%~dp0cpp_daqiri\dm_ext"
set QT_QPA_PLATFORM=offscreen
"%~dp0.venv\Scripts\python.exe" -m unittest test_dm_ext test_dm_control test_dm_viewer
exit /b
