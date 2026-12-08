@echo off
rem ONE-TIME: store the NetBooter user/password encrypted for this Windows user. Type the password at the hidden prompt (it is not shown, logged or copied to Drive).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0netbooter_setup.ps1"
pause
