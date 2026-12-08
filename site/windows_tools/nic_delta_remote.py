"""READ-ONLY, runs on an IGX via 'ssh igx python3 - < nic_delta_remote.py': snapshot `ethtool -S` of the
Mellanox/mlx5 interfaces twice, N seconds apart, and print counter deltas (drops/discards/out_of_buffer + packet totals).
Needs no sudo. Changes nothing."""
import os
import re
import subprocess
import sys
import time

SECONDS = 30
WANT = re.compile(r"(discard|drop|out_of_buffer|rx_packets_phy|rx_bytes_phy|rx_crc|rx_symbol|rx_corrected|rx_pcs|rx_buffer)", re.I)


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
    except Exception as e:  # noqa: BLE001
        return ""


def ifaces():
    out = []
    for name in sorted(os.listdir("/sys/class/net")):
        drv = re.search(r"driver:\s*(\S+)", run(["ethtool", "-i", name]))
        if drv and drv.group(1).startswith("mlx5"):
            out.append(name)
    return out


def snap(name):
    d = {}
    for line in run(["ethtool", "-S", name]).splitlines():
        m = re.match(r"\s*(\S+):\s+(\d+)\s*$", line)
        if m:
            d[m.group(1)] = int(m.group(2))
    return d


print("host", os.uname().nodename, time.strftime("%Y-%m-%d %H:%M:%S %Z"))
names = ifaces()
if not names:
    print("no mlx5 interfaces found via ethtool -i (ethtool missing or ports unbound from the kernel)")
    sys.exit(0)
a = {n: snap(n) for n in names}
t0 = time.time()
time.sleep(SECONDS)
b = {n: snap(n) for n in names}
dt = time.time() - t0
print(f"interval {dt:.1f} s, interfaces {names}")
for n in names:
    print(f"--- {n} ---")
    shown = 0
    for k in sorted(b[n]):
        if k in a[n] and WANT.search(k):
            d = b[n][k] - a[n][k]
            if d or k in ("rx_packets_phy", "rx_discards_phy", "rx_out_of_buffer"):
                print(f"  {k:40s} total {b[n][k]:>16d}  delta {d:>14d}  ({d / dt:,.1f}/s)")
                shown += 1
    if not shown:
        print("  (no matching counters / all zero)")
    rp = b[n].get("rx_packets_phy", 0) - a[n].get("rx_packets_phy", 0)
    dp = b[n].get("rx_discards_phy", 0) - a[n].get("rx_discards_phy", 0)
    oob = b[n].get("rx_out_of_buffer", 0) - a[n].get("rx_out_of_buffer", 0)
    if rp:
        print(f"  => discards_phy {100.0 * dp / (rp + dp):.4f}% of arriving packets; out_of_buffer {100.0 * oob / rp:.4f}%")
