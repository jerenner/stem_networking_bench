@echo off
rem STEP A, 1 of 3. Copies the 6 receiver files WITHOUT the software BitError filter (commit 8e988bb) to igx-daq2 and stages a PRIVATE copy of the
rem running remap source tree with them overlaid (~/claude_work/nofilter_src). Checks hashes. Touches nothing that is running. No sudo.
cd /d "%~dp0"
call :main > "%~dp0igx_nofilter_stage_results.txt" 2>&1
type "%~dp0igx_nofilter_stage_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
set R=%~dp0cpp_daqiri
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/nofilter_incoming"
scp -o BatchMode=yes "%R%\rx\stem_rx_main.cpp" "%R%\rx\stem_aux_output.cpp" "%R%\rx\stem_aux_output.h" "%R%\common\stem_kernels.cu" "%R%\common\stem_kernels.h" "%R%\supervisor\stem_supervisor_main.cpp" igx-daq2:claude_work/nofilter_incoming/
scp -o BatchMode=yes "%~dp0igx_nofilter_stage_remote.sh" "%~dp0igx_nofilter_build_remote.sh" igx-daq2:claude_work/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_nofilter_stage_remote.sh ~/claude_work/igx_nofilter_build_remote.sh; bash ~/claude_work/igx_nofilter_stage_remote.sh"
exit /b
