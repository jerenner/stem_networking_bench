@echo off
rem READ-ONLY network check for the DAQ net. Changes nothing. Output: net_results.txt
cd /d "%~dp0"
call :main > "%~dp0net_results.txt" 2>&1
type "%~dp0net_results.txt"
timeout /t 5
exit /b

:main
echo === %date% %time% ===
echo --- adapters (name, status, link speed) ---
powershell -NoProfile -Command "Get-NetAdapter | Format-Table Name,InterfaceDescription,Status,LinkSpeed -AutoSize | Out-String -Width 200"
echo --- IPv4 addresses ---
powershell -NoProfile -Command "Get-NetIPAddress -AddressFamily IPv4 | Format-Table InterfaceAlias,IPAddress,PrefixLength -AutoSize | Out-String -Width 200"
echo --- default route(s) ---
powershell -NoProfile -Command "Get-NetRoute -DestinationPrefix 0.0.0.0/0 | Format-Table InterfaceAlias,NextHop,RouteMetric -AutoSize | Out-String -Width 200"
echo --- ping DAQ hosts ---
for %%H in (192.168.111.11 192.168.111.12 192.168.111.90 192.168.111.254) do (
  ping -n 2 -w 1000 %%H | findstr /i "Reply Request unreachable"
  echo ^^^ %%H
)
echo --- ALL network devices incl. disabled/hidden (PnP) ---
powershell -NoProfile -Command "Get-PnpDevice -Class Net | Format-Table Status,Present,FriendlyName -AutoSize | Out-String -Width 220"
echo --- adapters incl. hidden ---
powershell -NoProfile -Command "Get-NetAdapter -IncludeHidden | Format-Table Name,InterfaceDescription,Status,MacAddress -AutoSize | Out-String -Width 220"
echo --- ARP table ---
arp -a
echo --- route print (IPv4) ---
route print -4
echo --- ssh client ---
where ssh
ssh -V
exit /b
