@echo off
rem ROLLBACK: restore the old default receiver image (stem_daqiri:burst-zmq) on igx-daq2. No sudo, starts/stops nothing. Receiver must be stopped.
cd /d "%~dp0"
ssh -o BatchMode=yes igx-daq2 bash -s < "%~dp0igx_rollback_burstzmq_remote.sh"
pause
