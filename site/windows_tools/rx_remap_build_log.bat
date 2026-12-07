@echo off
rem READ-ONLY: shows the compiler errors / the end of the last stem_daqiri:remap build (~/claude_work/remap_build.log on igx-daq2) -> rx_remap_build_log.txt
cd /d "%~dp0"
call :main > "%~dp0rx_remap_build_log.txt" 2>&1
type "%~dp0rx_remap_build_log.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "L=$HOME/claude_work/remap_build.log; ls -l $L; echo '-- error lines (with 3 lines before/after, first 80):'; grep -n -i -B3 -A3 -E 'error|fatal|undefined reference|failed' $L | cut -c1-240 | head -80; echo; echo '-- last 25 lines:'; tail -25 $L | cut -c1-240"
exit /b
