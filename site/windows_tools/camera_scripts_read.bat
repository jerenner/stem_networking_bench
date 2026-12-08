@echo off
rem READ-ONLY on the camera head 192.168.111.90: lists where start.sh / sensor_adc_config.sh / stop.sh live, prints their text, greps them for "gain", and prints the dsh help text.
rem Sends only read commands (see camera_scripts_read_cmds.txt). The camera password is typed by you at the ssh prompt (nothing shows); it is never stored, echoed or logged.
rem Why: the 2026-09 legacy DoEELS setup script set "dsh gain 0 0 0 0 0 0"; the current power-up sequence has no gain step. Result -> camera_scripts_read_results.txt
cd /d "%~dp0"
echo This will READ files on the camera head 192.168.111.90 (no writes). You will be asked for the camera password.
choice /c YN /m "Go"
if errorlevel 2 (echo Cancelled. & pause & exit /b 1)
call :main > "%~dp0camera_scripts_read_results.txt" 2>&1
type "%~dp0camera_scripts_read_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% === read-only camera head scripts
ssh -o HostKeyAlgorithms=+ssh-rsa -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15 root@192.168.111.90 < "%~dp0camera_scripts_read_cmds.txt"
echo ssh exit code %errorlevel%
exit /b
