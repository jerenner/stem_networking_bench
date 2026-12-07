@echo off
rem Copies stop_rx.sh / start_rx.sh to igx-daq2:~/claude_work/pc_tools/ (new folder, nothing existing is touched).
cd /d "%~dp0"
ssh igx-daq2 "mkdir -p ~/claude_work/pc_tools"
scp stop_rx.sh start_rx.sh igx-daq2:claude_work/pc_tools/
ssh igx-daq2 "chmod +x ~/claude_work/pc_tools/*.sh; ls -l ~/claude_work/pc_tools"
timeout /t 10
