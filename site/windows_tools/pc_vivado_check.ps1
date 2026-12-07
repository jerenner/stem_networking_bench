# READ-ONLY: can THIS PC host Vivado / hw_server for the HTG JTAG cable? Changes nothing.
$ErrorActionPreference = "SilentlyContinue"
"== host: $env:COMPUTERNAME   user: $env:USERNAME   $(Get-Date)"
$os = Get-CimInstance Win32_OperatingSystem
"os: $($os.Caption) $($os.Version) build $($os.BuildNumber)  arch: $($os.OSArchitecture)  PROC_ARCH: $env:PROCESSOR_ARCHITECTURE"
$cpu = Get-CimInstance Win32_Processor | Select-Object -First 1
"cpu: $($cpu.Name)  cores: $($cpu.NumberOfCores)  logical: $($cpu.NumberOfLogicalProcessors)"
"ram_GB: {0:N0}" -f ($os.TotalVisibleMemorySize/1MB)
Get-CimInstance Win32_LogicalDisk -Filter "DriveType=3" | ForEach-Object { "disk $($_.DeviceID) free_GB: {0:N0} of {1:N0}" -f ($_.FreeSpace/1GB), ($_.Size/1GB) }
"is_admin: " + ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
""
"== Xilinx / Vivado / hw_server already here?"
foreach ($p in "C:\Xilinx","D:\Xilinx","C:\AMD","C:\Program Files\Xilinx","C:\Program Files (x86)\Xilinx") { if (Test-Path $p) { "dir: $p"; Get-ChildItem $p | ForEach-Object { "   $($_.Name)" } } }
foreach ($b in "vivado","hw_server","xsdb","openFPGALoader","openocd") { $c = Get-Command $b; if ($c) { "bin: $b -> $($c.Source)" } }
Get-Service | Where-Object { $_.Name -match "Digilent|Xilinx|hw_server|FTDI" } | ForEach-Object { "service: $($_.Name) $($_.Status)" }
""
"== USB: JTAG cable present? (FTDI 0403 / Xilinx 03FD / Digilent)"
$u = Get-PnpDevice -PresentOnly | Where-Object { $_.InstanceId -match "VID_0403|VID_03FD|Digilent" -or $_.FriendlyName -match "Digilent|Xilinx|FTDI|JTAG" }
if ($u) { $u | ForEach-Object { "$($_.Status)  $($_.FriendlyName)  $($_.InstanceId)" } } else { "none of FTDI/Digilent/Xilinx present" }
"-- USB controllers:"
Get-PnpDevice -Class USB -PresentOnly | Where-Object { $_.FriendlyName -match "Host Controller|Root Hub" } | ForEach-Object { "  $($_.FriendlyName)" }
"-- USB devices (all, for reference):"
Get-PnpDevice -Class USB -PresentOnly | Where-Object { $_.FriendlyName -notmatch "Host Controller|Root Hub" } | ForEach-Object { "  $($_.FriendlyName)" }
""
"== network (ping / name only)"
foreach ($h in "192.168.111.254","192.168.111.12","192.168.111.11","mothership2.dhcp.lbl.gov","nersc_testbed.dhcp.lbl.gov","broadwell6") {
  $ip = (Resolve-DnsName $h -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress } | Select-Object -First 1).IPAddress
  $ok = Test-Connection $h -Count 1 -Quiet
  "$h  resolves: $ip  ping: $ok"
}
"-- addresses:"
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.IPAddress -notmatch "^127|^169" } | ForEach-Object { "  $($_.InterfaceAlias) $($_.IPAddress)/$($_.PrefixLength)" }
"ssh available: " + [bool](Get-Command ssh)
"internet (download.xilinx.com / amd.com 443): " + (Test-NetConnection download.xilinx.com -Port 443 -InformationLevel Quiet)
