@echo off
rem Copies the 5 changed receiver source files of the BAD-PIXEL FILTER v2 (zero flagged samples + BLR rows) (from this DoEELS folder) to igx-daq2 and stages a PRIVATE copy of the
rem cumulative source tree (~/claude_work/bpfc_src) with them overlaid. Checks hashes before and after. Touches nothing that is running. No sudo.
cd /d "%~dp0"
call :main > "%~dp0igx_bpfc_stage_results.txt" 2>&1
type "%~dp0igx_bpfc_stage_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
set R=%~dp0cpp_daqiri
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/bpfc_incoming"
scp -o BatchMode=yes "%R%\rx\stem_rx_main.cpp" "%R%\rx\stem_aux_output.cpp" "%R%\rx\stem_aux_output.h" "%R%\common\stem_kernels.cu" "%R%\common\stem_kernels.h" igx-daq2:claude_work/bpfc_incoming/
scp -o BatchMode=yes "%~dp0igx_bpfc_stage_remote.sh" "%~dp0igx_bpfc_build_remote.sh" igx-daq2:claude_work/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_bpfc_stage_remote.sh ~/claude_work/igx_bpfc_build_remote.sh; bash ~/claude_work/igx_bpfc_stage_remote.sh"
exit /b
