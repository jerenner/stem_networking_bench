@echo off
rem READ-ONLY: one login to the Arista (192.168.111.254), SHOW commands only (arista_board_cmds.txt):
rem   port status (link up/down, speed), error + discard counters, rates, MAC table of vlan 300, optics levels, LLDP.
rem Purpose: see why the HTG board ports 192.168.3.16, .22, .23 do not answer ping. Nothing is configured.
rem Run it BEFORE power-cycling the HTGs if possible (captures the current state).  Type the switch password ONCE;
rem it is not stored or logged.  At the first prompt just press Enter (user = admin).  Output -> rx_arista_board.txt
cd /d "%~dp0"
set SWUSER=admin
set /p SWUSER=Switch USER NAME (just press Enter for admin - do NOT type the password here): 
echo.
echo Type the switch password (nothing shows) and press Enter. About 20 s. Do not close this window.
call :main > "%~dp0rx_arista_board.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% === (login and password are asked on the console; not recorded)
(type "%~dp0arista_board_cmds.txt" & echo exit) | ssh -o StrictHostKeyChecking=accept-new %SWUSER%@192.168.111.254
exit /b
