@echo off
rem One-time VM setup for the DM viewer. Writes vm_setup_results.txt next to this file.
rem Checks DM's Python; installs pyzmq ONLY if missing; writes stem_daqiri_dm.pth pointing at this dm_ext folder.
pushd "%~dp0.."
set "OUT=%~dp0vm_setup_results.txt"
call "%~dp0find_gms_python.bat"
> "%OUT%" echo vm_setup %DATE% %TIME%
>> "%OUT%" echo dm_ext folder: %CD%
if not defined PY (
  >> "%OUT%" echo ERROR: DM Python GMS_VENV_PYTHON not found. Put the path of its python.exe in vm\python_path.txt
  goto done
)
>> "%OUT%" echo PY=%PY%
"%PY%" -c "import sys, numpy; print('python', sys.version.split()[0], 'numpy', numpy.__version__)" >> "%OUT%" 2>&1
"%PY%" -c "import zmq; print('pyzmq', zmq.__version__)" >> "%OUT%" 2>&1
if errorlevel 1 (
  >> "%OUT%" echo pyzmq missing - installing pyzmq==25.1.2
  "%PY%" -m pip install pyzmq==25.1.2 >> "%OUT%" 2>&1
  "%PY%" -c "import zmq; print('pyzmq now', zmq.__version__)" >> "%OUT%" 2>&1
)
"%PY%" install_dm_module_path.py >> "%OUT%" 2>&1
:done
popd
type "%OUT%"
echo.
echo Done. Results in vm_setup_results.txt. Closing in 15 s.
timeout /t 15
