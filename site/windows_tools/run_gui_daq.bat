@echo off
rem Standalone Qt GUI against the REAL receivers on 192.168.111.x (site/daq_111.json). Board tab disabled for now.
rem Observe first: do not press restart / bring-up / mask buttons until told.
cd /d "%~dp0"
set "DOEELS_SITE=%~dp0site\daq_111.json"
"%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\stem_daq_gui.py --site "%~dp0site\daq_111.json" --max-render-hz 1 --no-board-control > "%~dp0gui_log.txt" 2>&1
call "%~dp0update_from_drive.bat"
