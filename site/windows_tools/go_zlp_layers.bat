@echo off
rem READ-ONLY: per-column statistics of the ZLP block for every processing layer of the bursts 131-137 (2026-11-12): is the column structure of the counted frames
rem already present in raw / filtered / dark-subtracted / BLR / corrected data? noise and gain per column. Reads about 20 GB on igx-daq2: 10-15 minutes.
rem Output: zlp_layers_results.txt (summary) and zlp_layers_data_results.txt (npz). First it only CHECKS that the 14 burst files exist (it stops if one is missing).
rem Do NOT click inside this window while it runs.
cd /d "%~dp0"
call :main > "%~dp0zlp_layers_results.txt" 2>&1
type "%~dp0zlp_layers_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_layers.py zlp_layers_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/zlp_layers_run.sh; bash ~/claude_work/pc_tools/zlp_layers_run.sh"
scp -o BatchMode=yes igx-daq2:claude_work/zlp_layers/zlp_layers_data_results.txt "%~dp0zlp_layers_data_results.txt"
exit /b
