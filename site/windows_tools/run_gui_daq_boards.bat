@echo off
rem Standalone Qt GUI against the REAL receivers WITH the FPGA boards tab (bring-up, auto mask). Boards tab WRITES to hardware when you press its buttons.
rem If the GUI does not open, the reason is shown here (and kept in gui_log.txt).
cd /d "%~dp0"
set "DOEELS_SITE=%~dp0site\daq_111.json"
set "LOG=%~dp0gui_log.txt"
del "%LOG%" >nul 2>&1
if exist "%LOG%" echo gui_log.txt is locked by another program: logging to gui_log_alt.txt instead
if exist "%LOG%" set "LOG=%~dp0gui_log_alt.txt"
if not exist "%~dp0.venv\Scripts\python.exe" (
  echo Python of the GUI is missing: %~dp0.venv\Scripts\python.exe
  pause
  exit /b 1
)
"%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\stem_daq_gui.py --site "%~dp0site\daq_111.json" --max-render-hz 1 > "%LOG%" 2>&1
if errorlevel 1 (
  echo.
  echo The GUI exited with an error. Its output:
  type "%LOG%"
  pause
)
call "%~dp0update_from_drive.bat"
