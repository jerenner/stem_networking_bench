#!/bin/bash
# Runs ON igx-daq (192.168.111.11), read-only: how far can we reach igx-daq2 (192.168.111.12) from here? Distinguishes: switch/cable (no ARP),
# host network stack hung (ARP answers, no ICMP/ssh), host alive but sshd stuck (ping ok, port 22 closed).
T=192.168.111.12
echo "host $(hostname) $(date -u '+%F %T') UTC"
echo "-- interfaces with the DAQ net:"; ip -br addr | grep 192.168.111
IF=$(ip -o -4 addr | awk '/192\.168\.111\./{print $2; exit}'); echo "DAQ interface: $IF"
echo; echo "-- neighbour table entry for $T (REACHABLE/STALE = seen recently, FAILED/INCOMPLETE = no ARP answer):"; ip neigh show $T
echo; echo "-- ping x4:"; ping -c4 -W1 $T 2>&1 | tail -3
echo; echo "-- ARP probe x3 (answers even if the IP stack of the host is wedged but the NIC still replies):"
if command -v arping >/dev/null; then sudo -n arping -c3 -w4 -I "$IF" $T 2>&1 | tail -5 || arping -c3 -w4 -I "$IF" $T 2>&1 | tail -5; else echo "arping not installed"; fi
echo; echo "-- TCP port 22 / 5557 (supervisor control) / 5556 (data):"
for p in 22 5557 5556; do timeout 3 bash -c "echo > /dev/tcp/$T/$p" 2>/dev/null && echo "port $p: open" || echo "port $p: no answer"; done
echo; echo "-- link state/errors of the DAQ interface here:"; ip -s link show "$IF" | head -8; ethtool "$IF" 2>/dev/null | grep -E "Speed|Duplex|Link detected"
echo; echo "-- other known igx-daq2 addresses (100GE data side, from the site file): ping x2 each"
for a in 192.168.3.5; do echo -n "$a: "; ping -c2 -W1 $a 2>&1 | tail -1; done
