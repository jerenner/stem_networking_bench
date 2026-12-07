hostname; date; uptime
echo "-- listening on 5556/5557/5566/5567:"
ss -ltnp 2>/dev/null | grep -E ":(5556|5557|5566|5567) " || echo none
echo "-- supervisor/docker processes:"
ps -eo pid,etime,user,comm,args | grep -E "supervisor|stem_daqiri|docker run" | grep -v grep | cut -c1-200 || true
echo "-- logged-in sessions:"
who
echo "-- tmux/screen:"
command -v tmux screen || echo "neither installed"
tmux ls 2>&1 | head -3
screen -ls 2>&1 | head -3
echo "-- docker without sudo:"
docker ps --format "{{.Names}}  {{.Image}}  {{.Status}}" 2>&1 | head -5
echo "-- sudo without password?"
sudo -n true 2>&1 | head -1
echo "-- id:"
id
echo "-- start scripts:"
ls -l ~/claude_work/run_supervisor* 2>&1
