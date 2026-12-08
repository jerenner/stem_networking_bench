@echo off
rem Copies the 3 changed receiver source files of the BLR-WINDOW FIX (BLR baseline skips the pattern+meta rows) (from this DoEELS folder) to igx-daq2 and stages a PRIVATE copy of the
rem bcnt source tree (the currently deployed receiver) (~/claude_work/blrfix_src) with them overlaid. Checks hashes before and after. Touches nothing that is running. No sudo.
cd /d "%~dp0"
call :main > "%~dp0igx_blrfix_stage_results.txt" 2>&1
type "%~dp0igx_blrfix_stage_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
set R=%~dp0cpp_daqiri
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/blrfix_incoming"
scp -o BatchMode=yes "%R%\rx\stem_rx_main.cpp" "%R%\common\stem_kernels.cu" "%R%\common\stem_kernels.h" igx-daq2:claude_work/blrfix_incoming/
scp -o BatchMode=yes "%~dp0igx_blrfix_stage_remote.sh" "%~dp0igx_blrfix_build_remote.sh" igx-daq2:claude_work/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_blrfix_stage_remote.sh ~/claude_work/igx_blrfix_build_remote.sh; bash ~/claude_work/igx_blrfix_stage_remote.sh"
exit /b
