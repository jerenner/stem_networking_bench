@echo off
rem READ-ONLY on the burst files: reduce the 20 rx0 ZLP-sweep bursts on igx-daq2 (~3-5 min), then copy the ~40 MB result to Drive as zlp_data_results.txt (it is a binary npz in a .txt name so the Drive push picks it up). -> zlp_extract_results.txt
cd /d "%~dp0"
call :main > "%~dp0zlp_extract_results.txt" 2>&1
type "%~dp0zlp_extract_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_extract.py zlp_extract.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zlp_extract.sh 0"
scp -o BatchMode=yes igx-daq2:claude_work/zlp/zlp_data_rx0.npz "%~dp0zlp_data_results.txt"
exit /b
