@echo off
rem READ-ONLY: igx-daq2's 1G address (192.168.111.12) is down but its 100GE side answers from igx-daq: hop igx-daq -> daquser@192.168.3.5 and inspect its interfaces,
rem link state and kernel messages -> rx_igx2_inspect.txt. Needs ssh keys igx-daq -> igx-daq2; if it says Permission denied, use the manual command shown in the output.
cd /d "%~dp0"
call :main > "%~dp0rx_igx2_inspect.txt" 2>&1
type "%~dp0rx_igx2_inspect.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq "ssh -T -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=accept-new daquser@192.168.3.5 bash -s" < "%~dp0rx_igx2_inspect_remote.sh"
if errorlevel 1 echo (the hop failed: from a command window run   ssh igx-daq   and then   ssh daquser@192.168.3.5   and type the password; then run:  ip -br addr ; ip -br link ; dmesg -T ^| tail -50)
exit /b
