echo "host $(hostname) $(date)"
echo "-- supervisor console, scrollback, routine DPDK INFO lines removed (password lines removed):"
tmux capture-pane -p -J -t rx -S -6000 2>&1 | grep -v -i password | grep -v -E "^\[INFO\] /workspace/stem/third_party/daqiri" | tail -150
