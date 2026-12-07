@echo off
rem READ-ONLY: log in to the Arista (192.168.111.254) TWICE and read only SHOW commands (arista_cmds.txt) each time:
rem   per-port queue/VoQ drop counters for the IGX ports Et49/1 (igx-daq2 f0 = rx0?), Et47/1 (igx-daq2 f1 = rx1?), Et53/1, Et51/1,
rem   discard + error counters, and the MAC entries of the IGX ports.  Nothing is configured.  -> rx_arista_voq.txt
rem Run while the boards are streaming and the receivers are running.  You type the switch password TWICE (once per login,
rem about 10 s apart); it is not stored or logged. Prompts/errors stay on the screen; only the show output goes to the file.
rem The "show clock" line in each reading gives the exact interval, so the rates can be computed.
rem If a login does not work, open arista_cmds.txt, ssh in by hand, paste the lines, wait 10 s, repeat, save as rx_arista_voq.txt.
cd /d "%~dp0"
set SWUSER=admin
set /p SWUSER=Switch USER NAME (just press Enter for admin - do NOT type the password here): 
echo.
echo Two logins will be needed. Type the password (nothing shows) and press Enter, wait, then type it again when asked.
echo Total time about 30 s. Do not close this window.
call :main > "%~dp0rx_arista_voq.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% === (login and password are asked on the console; not recorded)
echo ##### READING 1 #####
(type "%~dp0arista_cmds.txt" & echo exit) | ssh -o StrictHostKeyChecking=accept-new %SWUSER%@192.168.111.254
ping -n 11 127.0.0.1 >nul
echo ##### READING 2 #####
(type "%~dp0arista_cmds.txt" & echo exit) | ssh -o StrictHostKeyChecking=accept-new %SWUSER%@192.168.111.254
exit /b
