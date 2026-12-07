@echo off
rem READ-ONLY: list the burst files of the ZLP sweep on igx-daq2 (last 12 h, metadata only). -> zlp_inventory_results.txt
cd /d "%~dp0"
call :main > "%~dp0zlp_inventory_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes zlp_inventory.py zlp_inventory.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "bash ~/claude_work/pc_tools/zlp_inventory.sh 720"
exit /b
