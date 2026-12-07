@echo off
rem Starts the mock DAQ on this VM at the viewer's default ports (stream 15556, control 15557), full 1024x3840 frames, float mode (runtime mode switching like igx-daq2), armed bursts count as written (no files).
rem Leave this window open while testing; close it (or Ctrl+C) to stop the mock. Do not click inside it.
pushd "%~dp0..\..\gui"
call "%~dp0find_gms_python.bat"
if not defined PY (echo DM Python not found - see vm\python_path.txt & timeout /t 15 & goto :eof)
echo Using %PY%
"%PY%" mock_stem_daq.py --pub-endpoint tcp://127.0.0.1:15556 --control-endpoint tcp://127.0.0.1:15557 --height 1024 --width 3840 --always-float --simulate-bursts --camera-control
popd
