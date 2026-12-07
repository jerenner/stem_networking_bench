@echo off
rem READ-ONLY on the burst files: compact inventory + reduction of the new ZLP-scan bursts rx0 numbers 2-59 and 91-102 on igx-daq2 (~5-8 min), then copy the result (~130 MB) to Drive as zlp_data_new_results.txt. -> zlp_extract_new_results.txt
cd /d "%~dp0"
call :main > "%~dp0zlp_extract_new_results.txt" 2>&1
type "%~dp0zlp_extract_new_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_extract2.py zlp_extract2.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zlp_extract2.sh 0 2-59,91-102"
scp -o BatchMode=yes igx-daq2:claude_work/zlp/zlp_data_new_rx0.npz "%~dp0zlp_data_new_results.txt"
exit /b
