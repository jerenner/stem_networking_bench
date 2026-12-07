@echo off
rem READ-ONLY: why does the bad-pixel filter leave dots behind? Classifies every dot it did not replace and sweeps the threshold (64/32/16) with the CPU
rem reference, on the files left by igx_bpf_test.bat. Runs ON igx-daq2 (about 6-8 min). -> bpf_unreplaced_results.txt (output appears when it finishes)
rem Do not click inside the window while it runs.
cd /d "%~dp0"
call :main > "%~dp0bpf_unreplaced_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes bpf_unreplaced.py bpf_unreplaced_remote.sh bad_pixel_filter_ref.py igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/bpf_unreplaced_remote.sh; bash ~/claude_work/pc_tools/bpf_unreplaced_remote.sh"
exit /b
