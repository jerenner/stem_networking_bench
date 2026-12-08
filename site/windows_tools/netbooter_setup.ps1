# One-time: store the NetBooter login encrypted (Windows DPAPI, readable only by THIS Windows user on THIS PC). Nothing is echoed or sent anywhere.
$dir = Join-Path $env:USERPROFILE ".doeels"
New-Item -ItemType Directory -Force -Path $dir | Out-Null
$u = Read-Host "NetBooter user name (just press Enter for admin)"
if (-not $u) { $u = "admin" }
$p = Read-Host "NetBooter password (typing is hidden)" -AsSecureString
$blob = ConvertFrom-SecureString $p
[IO.File]::WriteAllText((Join-Path $dir "netbooter.cred"), $u + "`n" + $blob, [Text.Encoding]::ASCII)
"Saved encrypted credentials to $dir\netbooter.cred"
