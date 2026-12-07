@echo off
rem TOP-HALF DEMO VIEW of the GUI (master HTG only): continuous 480-row x 3264-column image, the bottom-half columns shifted up. Separate script: the normal GUI (run_gui_daq_boards.bat) is untouched.
rem Same options as the normal GUI; boards tab WRITES to hardware when you press its buttons. Log: gui_demo_results.txt (reaches Drive with update_from_drive).
cd /d "%~dp0"
set "DOEELS_SITE=%~dp0site\daq_111.json"
set "LOG=%~dp0gui_demo_results.txt"
del "%LOG%" >nul 2>&1
if exist "%LOG%" echo gui_demo_results.txt is locked by another program: logging to gui_demo_alt.txt instead
if exist "%LOG%" set "LOG=%~dp0gui_demo_alt.txt"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Python of the GUI is missing: %~dp0.venv\Scripts\python.exe
  pause
  exit /b 1
)
if not exist "%~dp0cpp_daqiri\gui\stem_daq_gui_demo.py" (
  echo stem_daq_gui_demo.py is not here yet: run update_from_drive.bat after the demo branch was deployed
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\stem_daq_gui_demo.py --site "%~dp0site\daq_111.json" --max-render-hz 1 > "%LOG%" 2>&1
if errorlevel 1 (
  echo.
  echo The demo GUI exited with an error. Its output:
  type "%LOG%"
  pause
)
call "%~dp0update_from_drive.bat"
