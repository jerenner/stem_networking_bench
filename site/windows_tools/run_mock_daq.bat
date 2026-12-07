@echo off
rem Start the synthetic DAQ on this PC (endpoints match the DM viewer defaults). Close the window to stop.
cd /d "%~dp0"
echo Mock DAQ publishing on 127.0.0.1:15556 / control 15557. Leave this window open.
"%~dp0.venv\Scripts\python.exe" cpp_daqiri\gui\mock_stem_daq.py --pub-endpoint tcp://127.0.0.1:15556 --control-endpoint tcp://127.0.0.1:15557 --height 1024 --width 3840
timeout /t 5
