echo "-- can igx-daq2 reach the camera head directly?"
ping -c 2 -W 1 192.168.111.90 | tail -3
(exec 3<>/dev/tcp/192.168.111.90/22) 2>&1 && echo "tcp 22 on .90: open" || echo "tcp 22 on .90: closed/unreachable"
echo "-- jump host / camera settings in the supervisor yaml (passwords hidden):"
grep -n -i -E "jump|camera|ssh_host|host:|mode:" ~/claude_work/doeels_supervisor.yaml | grep -v -i password | cut -c1-160
echo "-- yaml backups present:"
ls -l ~/claude_work/doeels_supervisor.yaml* | cut -c1-120
