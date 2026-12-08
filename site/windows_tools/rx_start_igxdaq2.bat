@echo off
rem Start the supervisor on igx-daq2 inside a tmux session named rx (survives this window closing).
rem You type the daquser sudo password in this window; then press Ctrl+B, then D, to detach (leaves it running).
cd /d "%~dp0"
echo Refuses to start if ports 5556/5557 are already in use.
ssh igx-daq2 "ss -ltn | grep -E ':(5556|5557) '" && (echo A supervisor is already running. Not starting. & pause & exit /b 1)
ssh -t igx-daq2 "tmux new -A -s rx ~/claude_work/run_supervisor_doeels"
