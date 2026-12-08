@echo off
rem READ-ONLY on the burst files: per-frame reduction of the ZLP block (native rows) of the 2026-11-11 intense-ZLP scan, rx0 bursts 0-32, on igx-daq2 (~3-5 min), result (~150 MB) copied to Drive as zlp_native2_results.txt. -> zlp_native2_log_results.txt
cd /d "%~dp0"
call :main > "%~dp0zlp_native2_log_results.txt" 2>&1
type "%~dp0zlp_native2_log_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_native2.py zlp_native2.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zlp_native2.sh 0 0-32"
scp -o BatchMode=yes igx-daq2:claude_work/zlp/zlp_native2_rx0.npz "%~dp0zlp_native2_results.txt"
exit /b
