echo "host $(hostname) $(date)"
echo "-- stem_daqiri processes (pid, elapsed, name):"
ps -eo pid,etime,comm | grep stem_daqiri | grep -v grep || echo none
echo "-- supervisor tmux session rx: last 120 lines:"
tmux capture-pane -p -t rx -S -120 2>&1 | grep -v -i password | tail -120
