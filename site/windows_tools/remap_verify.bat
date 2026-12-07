@echo off
rem READ-ONLY: checks the receiver-side sensor remap on igx-daq2. Prerequisite: take ONE raw_filtered (or raw) burst, beam OFF, while the receiver runs with sensor_remap.map 10c-site1-H5.
rem (e.g. GUI Live controls: burst stage raw_filtered, 1 capture, Arm). Output: remap_verify_results.txt
cd /d "%~dp0"
call :main > "%~dp0remap_verify_results.txt" 2>&1
type "%~dp0remap_verify_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes remap_verify.py remap_verify_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/remap_verify_run.sh; bash ~/claude_work/pc_tools/remap_verify_run.sh"
exit /b
