@echo off
rem READ-ONLY: per-row means of the reference rows 0-31 / 992-1023 of a few bursts + the dark (BLR-row study). Runs ON igx-daq2, ~1-2 min.
rem Output: colpat_refrows_results.txt (summary) and colpat_ref_results.txt (npz with all profiles). Do NOT click inside this window while it runs.
cd /d "%~dp0"
call :main > "%~dp0colpat_refrows_results.txt" 2>&1
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp -o BatchMode=yes colpat_refrows.py colpat_refrows_run.sh igx-daq2:claude_work/pc_tools/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/pc_tools/colpat_refrows_run.sh; bash ~/claude_work/pc_tools/colpat_refrows_run.sh"
scp -o BatchMode=yes igx-daq2:claude_work/colpat/colpat_ref_results.txt "%~dp0colpat_ref_results.txt"
exit /b
