@echo off
rem Sets PY to DigitalMicrograph's Python (GMS_VENV_PYTHON). Override: put the full python.exe path in python_path.txt here.
set "PY="
if exist "%~dp0python_path.txt" set /p PY=<"%~dp0python_path.txt"
if defined PY goto :eof
for /d %%D in ("%ProgramData%\*") do if exist "%%D\envs\GMS_VENV_PYTHON\python.exe" set "PY=%%D\envs\GMS_VENV_PYTHON\python.exe"
if defined PY goto :eof
for /d %%D in ("%ProgramFiles%\Gatan\*" "%ProgramData%\Gatan\*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
