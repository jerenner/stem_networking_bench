@echo off
rem SECOND GUI window for the igx-daq receiver (slave board's half). Images/controls only: the boards tab is OFF here
rem (only ONE GUI should talk to the boards; use run_gui_daq_boards.bat for that).
cd /d "%~dp0"
set "DOEELS_SITE=%~dp0site\daq_111.json"
"%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\stem_daq_gui.py --site "%~dp0site\daq_111.json" --stream-endpoint tcp://192.168.111.11:5556 --control-endpoint tcp://192.168.111.11:5557 --no-board-control --max-render-hz 1 > "%~dp0gui_aux_log.txt" 2>&1
call "%~dp0update_from_drive.bat"
