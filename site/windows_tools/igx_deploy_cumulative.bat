@echo off
rem Makes the CUMULATIVE image the default receiver on igx-daq2 (edits ~/claude_work/run_supervisor_doeels, backup kept). No sudo, starts/stops nothing.
rem Receiver and demo must be stopped. Then start production with rx_start_igxdaq2.bat. Rollback: igx_rollback_burstzmq.bat
cd /d "%~dp0"
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_deploy_cumulative_remote.sh"
pause
