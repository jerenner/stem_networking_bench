@echo off
rem Copies the 8 changed receiver source files of the SENSOR REMAP (full column/row remap in the tile gather, selectable at start-up) plus the table file sensor_remaps.json (from this DoEELS folder) to igx-daq2 and stages a PRIVATE copy of the
rem blrfix source tree (the currently deployed receiver) (~/claude_work/remap_src) with them overlaid. Checks hashes before and after. Touches nothing that is running. No sudo.
cd /d "%~dp0"
call :main > "%~dp0igx_remap_stage_results.txt" 2>&1
type "%~dp0igx_remap_stage_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
set R=%~dp0cpp_daqiri
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/remap_incoming"
scp -o BatchMode=yes "%R%\rx\stem_rx_main.cpp" "%R%\rx\stem_aux_output.cpp" "%R%\rx\stem_aux_output.h" "%R%\common\stem_kernels.cu" "%R%\common\stem_kernels.h" "%R%\common\stem_sensor_remap.h" "%R%\supervisor\stem_supervisor_main.cpp" "%R%\supervisor\stem_restart_guard.h" "%R%\configs\sensor_remaps.json" igx-daq2:claude_work/remap_incoming/
scp -o BatchMode=yes "%~dp0igx_remap_stage_remote.sh" "%~dp0igx_remap_build_remote.sh" igx-daq2:claude_work/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_remap_stage_remote.sh ~/claude_work/igx_remap_build_remote.sh; bash ~/claude_work/igx_remap_stage_remote.sh"
exit /b
