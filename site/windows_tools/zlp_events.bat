@echo off
rem READ-ONLY: single-electron-event analysis of the ZLP block (bursts 133-136, receiver 0, on igx-daq2): pixel-value histograms, moment gains per column
rem (mean/variance/third cumulant) and local-maximum event statistics in the beam region and in control columns. 3-6 minutes.
rem Output: zlp_events_results.txt (summary) and zlp_events_data_results.txt (npz). Do NOT click inside this window while it runs.
cd /d "%~dp0"
call :main > "%~dp0zlp_events_results.txt" 2>&1
type "%~dp0zlp_events_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_events.py zlp_events_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/zlp_events_run.sh; bash ~/claude_work/pc_tools/zlp_events_run.sh"
scp -o BatchMode=yes igx-daq2:claude_work/zlp_events/zlp_events_data_results.txt "%~dp0zlp_events_data_results.txt"
exit /b
