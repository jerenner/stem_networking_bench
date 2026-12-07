#!/bin/bash
# Runs ON igx-daq2, reached over the 100GE side (192.168.3.5) because its 1G management address 192.168.111.12 is down. READ-ONLY.
echo "host $(hostname) $(date -u '+%F %T') UTC; $(uptime)"
echo; echo "-- addresses:"; ip -br addr
echo; echo "-- links (state):"; ip -br link
echo; echo "-- speed/link per physical NIC:"
for i in $(ls /sys/class/net | grep -v -E '^(lo|docker|veth|br-)'); do echo -n "$i: "; (ethtool $i 2>/dev/null | grep -E "Speed|Link detected" | tr -d '\n'); echo; done
echo; echo "-- 192.168.111.x configured?"; ip -o -4 addr | grep 192.168.111 || echo "NO 192.168.111.x address on this host"
echo; echo "-- NetworkManager devices (if any):"; command -v nmcli >/dev/null && nmcli -t -f DEVICE,TYPE,STATE,CONNECTION device 2>&1 | head -12 || echo "nmcli not installed"
echo; echo "-- kernel messages about the NICs / link changes / resets (last 40):"
(dmesg -T 2>/dev/null || sudo -n dmesg -T 2>/dev/null) | grep -i -E "enP|eth|link is|NIC Link|reset|tx timeout|nvgpu|nvethernet|Call Trace" | tail -40 || echo "dmesg not readable without sudo"
echo; echo "-- listening ports of interest:"; ss -ltn 2>/dev/null | grep -E ":(22|5556|5557) " || echo "none of 22/5556/5557 listening"
echo; echo "-- netplan / interface config for the 1G port:"; grep -rl "192.168.111.12" /etc/netplan /etc/NetworkManager/system-connections 2>/dev/null | head -3
echo; echo "-- processes: docker/receiver"; ps -eo pid,etime,cmd | grep -E "stem_daqiri|docker run" | grep -v grep | cut -c1-140 | head -6
