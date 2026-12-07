@echo off
rem Sets threshold: 0 in the bad_pixel_filter block of the supervisor yaml on igx-daq2 (backup kept). No sudo, starts/stops nothing.
rem Effective at the next container (re)start. -> igx_bpf_thr0_results.txt
cd /d "%~dp0"
call :main > "%~dp0igx_bpf_thr0_results.txt" 2>&1
type "%~dp0igx_bpf_thr0_results.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_bpf_thr0_remote.sh"
exit /b
