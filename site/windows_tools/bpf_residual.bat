@echo off
rem READ-ONLY: runs the dot finder (dot_hunt.py, threshold 64) on the bad-pixel test's UNFILTERED raw burst and its FILTERED burst (both left on igx-daq2
rem by igx_bpf_test.bat) so the dots before/after can be compared with the identical method. Runs ON igx-daq2, ~3 min. -> bpf_residual_results.txt
rem Do not click inside the window while it runs.
cd /d "%~dp0"
call :main > "%~dp0bpf_residual_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes dot_hunt.py bpf_residual_remote.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/bpf_residual_remote.sh; bash ~/claude_work/pc_tools/bpf_residual_remote.sh"
exit /b
