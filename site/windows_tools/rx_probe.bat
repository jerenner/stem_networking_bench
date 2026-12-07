@echo off
rem READ-ONLY look at both IGXs: ports, processes, how the start scripts work. Starts/stops nothing.
cd /d "%~dp0"
call :main > "%~dp0rx_probe.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
echo --- ports from this PC ---
powershell -NoProfile -Command "foreach($t in '192.168.111.12:5556','192.168.111.12:5557','192.168.111.11:5556','192.168.111.11:5557'){ $h,$p=$t.Split(':'); $r=Test-NetConnection $h -Port $p -WarningAction SilentlyContinue; '{0} open={1}' -f $t,$r.TcpTestSucceeded }"
echo --- camera head ---
ping -n 2 -w 1000 192.168.111.90 | findstr /i "Reply timed unreachable"
for %%H in (igx-daq2 igx-daq) do (
  echo.
  echo ############ %%H ############
  ssh -o BatchMode=yes %%H bash -s < "%~dp0probe_remote.sh"
)
exit /b
