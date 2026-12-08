@echo off
rem READ-ONLY, no sudo: how is the receiver supervisor on igx-daq2 running (docker run command line, image tag, tmux session, run script)? -> rx_stopdiag.txt
cd /d "%~dp0"
call :main > "%~dp0rx_stopdiag.txt" 2>&1
type "%~dp0rx_stopdiag.txt"
call "%~dp0update_from_drive.bat"
exit /b

:main
echo === %date% %time% ===
echo -- this PC's rx_stop_igxdaq2.bat uses the new image filter? (should print: ancestor-free awk filter)
findstr /C:"awk" "%~dp0rx_stop_igxdaq2.bat" >nul && echo NEW stop script on this PC || echo OLD stop script on this PC (run update_from_drive.bat)
ssh -o BatchMode=yes igx-daq2 "echo '-- processes:'; ps -eo pid,user,etime,args | grep -E 'docker (run|kill)|stem_daqiri_sup|stem_daqiri_rx' | grep -v grep | cut -c1-700; echo; echo '-- tmux sessions:'; tmux ls 2>&1; echo; echo '-- image tag in the run script:'; grep -o 'stem_daqiri:[A-Za-z0-9._-]*' ~/claude_work/run_supervisor_doeels | sort | uniq -c"
exit /b
