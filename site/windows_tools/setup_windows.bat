@echo off
rem One-time setup + offline tests. Output also saved to results.txt next to this file.
cd /d "%~dp0"
set PY=
where py >nul 2>nul && set PY=py -3
if not defined PY where python >nul 2>nul && set PY=python
if not defined PY (
  echo No Python found on PATH. Install Python 3 from python.org or the Microsoft Store, then rerun.
  pause
  exit /b 1
)
call :main > "%~dp0results.txt" 2>&1
type "%~dp0results.txt"
timeout /t 5
exit /b

:main
echo === %date% %time% === using: %PY%
%PY% --version
%PY% -m venv "%~dp0.venv"
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
"%~dp0.venv\Scripts\python.exe" -m pip install --quiet numpy pyzmq pyqtgraph PySide6
cd /d "%~dp0cpp_daqiri\dm_ext"
set QT_QPA_PLATFORM=offscreen
"%~dp0.venv\Scripts\python.exe" check_dm_environment.py
"%~dp0.venv\Scripts\python.exe" -m unittest test_dm_ext test_dm_control test_dm_viewer
exit /b
