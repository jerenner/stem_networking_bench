@echo off
rem Copies the CURRENT helper scripts to the checkout on igx-daq2: the dark builder (scripts\dark\take_dark_from_bursts.py: records filter state, sensor map and tiles in the dark) and the alignment measurement
rem (scripts\align\find_pattern_rows.py: undoes the receiver sensor remap before measuring the links; Align frames needs it with a sensor map) to the checkout on igx-daq2
rem (~/claude_work/stem_networking_bench/scripts/dark/). Backup kept as take_dark_from_bursts.py.bak_meta. No sudo, starts/stops nothing.
cd /d "%~dp0"
call :main > "%~dp0igx_update_dark_helper_results.txt" 2>&1
type "%~dp0igx_update_dark_helper_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 "mkdir -p ~/claude_work/dark_helper_incoming"
scp -o BatchMode=yes "%~dp0scripts\dark\take_dark_from_bursts.py" igx-daq2:claude_work/dark_helper_incoming/
scp -o BatchMode=yes "%~dp0scripts\align\find_pattern_rows.py" igx-daq2:claude_work/dark_helper_incoming/
scp -o BatchMode=yes "%~dp0igx_update_dark_helper_remote.sh" igx-daq2:claude_work/
ssh -o BatchMode=yes igx-daq2 "sed -i 's/\r$//' ~/claude_work/igx_update_dark_helper_remote.sh; bash ~/claude_work/igx_update_dark_helper_remote.sh"
exit /b
