@echo off
rem READ-ONLY on the burst files: per-frame analysis of the ZLP block (native rows vs 4-row binning) of rx0 bursts 9, 12, 13 on igx-daq2 (~1-2 min), result copied to Drive as zlp_native_results.txt (npz). -> zlp_native_log_results.txt
cd /d "%~dp0"
call :main > "%~dp0zlp_native_log_results.txt" 2>&1
type "%~dp0zlp_native_log_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_native.py zlp_native.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zlp_native.sh 0 9,12,13"
scp -o BatchMode=yes igx-daq2:claude_work/zlp/zlp_native_rx0.npz "%~dp0zlp_native_results.txt"
exit /b
