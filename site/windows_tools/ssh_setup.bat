@echo off
rem One-time: make an ssh key on this PC, add igx-daq2/igx-daq aliases, install the key on both IGXs.
rem You will be asked for the daquser password ONCE PER HOST (typed in this window). Safe to rerun.
cd /d "%~dp0"
set "SSHDIR=%USERPROFILE%\.ssh"
if not exist "%SSHDIR%" mkdir "%SSHDIR%"
set "KEY=%SSHDIR%\id_ed25519"
if not exist "%KEY%" ssh-keygen -q -t ed25519 -N "" -f "%KEY%"
findstr /c:"Host igx-daq2" "%SSHDIR%\config" >nul 2>nul
if errorlevel 1 (
  echo.>>"%SSHDIR%\config"
  echo Host igx-daq2>>"%SSHDIR%\config"
  echo   HostName 192.168.111.12>>"%SSHDIR%\config"
  echo   User daquser>>"%SSHDIR%\config"
  echo   IdentityFile %KEY%>>"%SSHDIR%\config"
  echo   StrictHostKeyChecking accept-new>>"%SSHDIR%\config"
  echo   ConnectTimeout 8>>"%SSHDIR%\config"
  echo Host igx-daq>>"%SSHDIR%\config"
  echo   HostName 192.168.111.11>>"%SSHDIR%\config"
  echo   User daquser>>"%SSHDIR%\config"
  echo   IdentityFile %KEY%>>"%SSHDIR%\config"
  echo   StrictHostKeyChecking accept-new>>"%SSHDIR%\config"
  echo   ConnectTimeout 8>>"%SSHDIR%\config"
  echo Added igx-daq2 and igx-daq to %SSHDIR%\config
)
for %%H in (igx-daq2 igx-daq) do (
  ssh -o BatchMode=yes %%H true >nul 2>nul
  if errorlevel 1 (
    echo.
    echo === Installing key on %%H: type the daquser password when asked ===
    type "%KEY%.pub" | ssh -o BatchMode=no %%H "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
  ) else (
    echo %%H: key already works
  )
)
echo.
echo === Test (no password should be asked) ===
ssh -o BatchMode=yes igx-daq2 hostname
ssh -o BatchMode=yes igx-daq hostname
timeout /t 15
