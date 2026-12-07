#!/bin/bash
# Start the supervisor on igx-daq2 inside tmux session "rx". Refuses if ports are busy. Detach with Ctrl+B then D.
if ss -ltn | grep -q -E ':(5556|5557) '; then echo "ports 5556/5557 busy: a supervisor is already running. Not starting."; exit 1; fi
exec tmux new -s rx ~/claude_work/run_supervisor_doeels
