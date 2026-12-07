@echo off
rem Install pyzmq into DigitalMicrograph's Python and expose dm_ext to it.
rem MUST be run as Administrator (right-click > Run as administrator).
cd /d "%~dp0"
set GPY=
for %%R in ("%ProgramData%\Miniconda3" "%ProgramData%\miniconda3" "%ProgramData%\Anaconda3" "%ProgramData%\anaconda3") do (
  if exist "%%~R\envs\GMS_VENV_PYTHON\python.exe" if not defined GPY set "GPY=%%~R\envs\GMS_VENV_PYTHON\python.exe"
)
if not defined GPY (
  echo Could not find GMS_VENV_PYTHON under %ProgramData%. Searching...
  for /f "delims=" %%F in ('dir /s /b "%ProgramData%\python.exe" 2^>nul ^| findstr /i GMS_VENV_PYTHON') do if not defined GPY set "GPY=%%F"
)
if not defined GPY (
  echo NOT FOUND. Send me this message.
  pause
  exit /b 1
)
call :main > "%~dp0install_results.txt" 2>&1
type "%~dp0install_results.txt"
timeout /t 5
exit /b

:main
echo === %date% %time% ===
echo GMS python: %GPY%
"%GPY%" --version
"%GPY%" -m pip install -r "%~dp0cpp_daqiri\dm_ext\requirements_dm.txt"
"%GPY%" "%~dp0cpp_daqiri\dm_ext\install_dm_module_path.py"
"%GPY%" -m pip list 2>&1 | findstr /i "numpy pyzmq"
exit /b
