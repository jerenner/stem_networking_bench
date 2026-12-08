@echo off
rem Pull the latest DoEELS files from Google Drive into Documents\DoEELS and push logs back for Claude.
rem Needs Google Drive for Desktop on this PC (folder "DoEELS_deploy" in My Drive). Safe to rerun.
set "DEST=%~dp0"
set "SRC="
for %%P in ("G:\My Drive\DoEELS_deploy" "H:\My Drive\DoEELS_deploy" "I:\My Drive\DoEELS_deploy" "%USERPROFILE%\My Drive\DoEELS_deploy" "%USERPROFILE%\Google Drive\My Drive\DoEELS_deploy" "%USERPROFILE%\Google Drive\DoEELS_deploy") do (
  if exist "%%~P\" if not defined SRC set "SRC=%%~P"
)
if not defined SRC (
  echo Could not find the Drive folder DoEELS_deploy. Is Google Drive for Desktop running and signed in?
  echo Looked in G:\ H:\ I:\ My Drive and %USERPROFILE%\My Drive.
  pause
  exit /b 1
)
echo From: %SRC%
echo To:   %DEST%
rem copy new/changed files only; never delete here; keep local venv and logs
robocopy "%SRC%" "%DEST%." /E /XO /XD .venv from_pc __pycache__ /XF *_results.txt results.txt gui_log.txt /R:2 /W:2 /NFL /NDL /NJH /NP
if errorlevel 8 echo WARNING: some files could not be copied (locked by another program?) - continuing so your logs still reach Drive. Run this again later.
rem push logs back to Drive for Claude
if not exist "%SRC%\from_pc" mkdir "%SRC%\from_pc"
for %%F in (results.txt gui_log.txt *_results.txt rx_*.txt board_*.txt *_status.txt) do (
  if exist "%DEST%%%F" copy /Y "%DEST%%%F" "%SRC%\from_pc\%%F" >nul
)
echo Logs copied to Drive\DoEELS_deploy\from_pc. Done.
timeout /t 5
