@echo off
rem Standalone Qt GUI against the synthetic DAQ on this PC (no hardware). Close the GUI, then the mock window.
cd /d "%~dp0"
start "Mock DAQ" "%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\mock_stem_daq.py --pub-endpoint tcp://127.0.0.1:15556 --control-endpoint tcp://127.0.0.1:15557 --height 1024 --width 3840
timeout /t 3 >nul
set QT_QPA_PLATFORM=
"%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\stem_daq_gui.py --stream-endpoint tcp://127.0.0.1:15556 --control-endpoint tcp://127.0.0.1:15557 --no-board-control > "%~dp0gui_log.txt" 2>&1
type "%~dp0gui_log.txt"
timeout /t 5
