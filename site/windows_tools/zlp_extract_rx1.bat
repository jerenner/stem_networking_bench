@echo off
rem READ-ONLY on the burst files: reduce the 20 rx1 ZLP-sweep bursts (same sweep, other receiver) on igx-daq2 (~3-5 min), then copy the result to Drive as zlp_data_rx1_results.txt. -> zlp_extract_rx1_results.txt
cd /d "%~dp0"
call :main > "%~dp0zlp_extract_rx1_results.txt" 2>&1
type "%~dp0zlp_extract_rx1_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_extract.py zlp_extract.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zlp_extract.sh 1"
scp -o BatchMode=yes igx-daq2:claude_work/zlp/zlp_data_rx1.npz "%~dp0zlp_data_rx1_results.txt"
exit /b
