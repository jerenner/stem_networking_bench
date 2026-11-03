#!/usr/bin/env python3
"""Long-term liveness log of the two HTG-940 boards and the IGX receivers (cron, every minute, on a site host).

usage: python3 tlbbtc_liveness.py [--site site.json]   # one sample, appended to <logs.liveness_dir>/YYYYMMDD.log
cron (on the rx IGX): * * * * * flock -n /tmp/tlbbtc_liveness.lock timeout 55 python3 <repo>/scripts/fpga/tlbbtc_liveness.py
                      >> <logs.liveness_dir>/cron.err 2>&1

Per sample (one line, key=value):
  boards (slow control through the host on each board's 1G cable, site file):  frame number 0x042C, readout 0x0424, rx_valid 0x0421, align 0x0426,
      frame link 0x042A / counters 0x042D / errors 0x042E, CMAC flags of the 4 ports (0x0120 + 0x10*i)
  receiver ports (ethtool -S): rx_packets_phy, rx_bytes_phy, rx_discards_phy, rx_vport_broadcast_packets
  pings from each receiver host to the 8 board ports (site board_data_ips)
Deltas against the previous sample (state file) give per-second rates; verdict:
  OK         data on every IGX port and both frame counters advancing
  STALL      frame counters advance but no data at the IGX (the 2026-10-29 symptom)
  NOREADOUT  a frame counter did not advance
  NOREPLY    a board did not answer slow control
  IMBALANCE  (only if otherwise OK) the slowest IGX port carries < 60 % of the fastest: e.g. ARP flux, all traffic on one port (2026-11-02)
  DROPS      (only if otherwise OK) a port discards > 0.5 % of its packets: a receiver that cannot keep up, or none running (x8 slot, 2026-11-02)
  PARTIAL    (only if otherwise OK) the mean port rate is < 70 % of what the enabled tiles should give (~1.227 Gb/s per enabled tile and port,
             measured with 48 live tiles = 58.9 Gb/s per port): the 35 Gb/s-per-port state after a link drop looks like this
ARP broadcasts/s per port is logged too: ~35-50/s = boards pushing UDP (lookups for the nonexistent .7-.10), ~0.5/s = none.
"""
import argparse
import json
import os
import time

import site_ops

NIC_KEYS = ["rx_packets_phy", "rx_bytes_phy", "rx_discards_phy", "rx_vport_broadcast_packets"]
REGS = [0x042C, 0x0424, 0x0421, 0x0426, 0x042A, 0x042D, 0x042E, 0x0120, 0x0130, 0x0140, 0x0150, 0x0420]

NIC_SH = r"""
for i in %s; do ethtool -S $i | awk -v i=$i '/^ +(%s):/{sub(":","",$1); print i, $1, $2}'; done
for ip in %s; do (ping -c2 -i0.2 -W1 -I %s -q $ip >/dev/null 2>&1 && echo ping ${ip##*.} 1 || echo ping ${ip##*.} 0) & done; wait
"""


GBPS_PER_TILE_PORT = 58.9 / 48  # measured 2026-11-02 (build10d, 48 live tiles): 58.9 Gb/s on each of the 4 IGX 100G ports
IMBALANCE_RATIO, DROP_FRACTION, PARTIAL_RATIO = 0.6, 0.005, 0.7
ALL_TILES = 0x3FFFFFFF


def classify_rates(rates: dict, enabled_tiles) -> str | None:
    """rates: {port: (gbps, kpps, disc_kps)} of one sample. Returns IMBALANCE, DROPS, PARTIAL or None (looks fine)."""
    if not rates:
        return None
    gbps = [v[0] for v in rates.values()]
    if max(gbps) > 5 and min(gbps) < IMBALANCE_RATIO * max(gbps):
        return "IMBALANCE"
    if any(kpps > 100 and disc > max(1.0, DROP_FRACTION * kpps) for _g, kpps, disc in rates.values()):
        return "DROPS"
    if enabled_tiles and sum(gbps) / len(gbps) < PARTIAL_RATIO * enabled_tiles * GBPS_PER_TILE_PORT:
        return "PARTIAL"
    return None


def run(site, key, cmd, timeout=40):
    try:
        return site_ops.run_on(site, key, cmd, timeout=timeout).stdout
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", help="site file (default $DOEELS_SITE or site/lbl_bench.json)")
    site = site_ops.doeels_site.load(ap.parse_args().site)
    LOGDIR = os.path.expanduser(site.data.get("logs", {}).get("liveness_dir", "~/claude_work/liveness"))
    STATE = os.path.join(LOGDIR, ".state.json")
    PORTS = {site.ssh(key): r["ports"] for key, r in site.receivers.items()}
    SRC_IP = {site.ssh(key): r["src_ip"] for key, r in site.receivers.items()}
    KEY = {site.ssh(key): key for key in site.receivers}
    os.makedirs(LOGDIR, exist_ok=True)
    now = time.time()
    cur = {"t": now, "nic": {}, "boards": {}}
    for b, board in (("m", "master"), ("s", "slave")):
        for attempt in range(3):  # UDP port 21315 can be busy while someone else talks to the boards
            try:
                cur["boards"][b] = site_ops.board_ops(site, board, *[f"read:{a:#06x}" for a in REGS], timeout=40)
                break
            except Exception:
                time.sleep(5)
    pings = []
    for host, ifs in PORTS.items():
        for line in run(site, KEY[host], NIC_SH % (" ".join(ifs), "|".join(NIC_KEYS), " ".join(site.board_data_ips),
                                                     SRC_IP[host])).splitlines():
            f = line.split()
            if f[0] == "ping":
                pings.append(f"{SRC_IP[host].split('.')[-1]}>{f[1]}:{f[2]}")
            elif len(f) == 3:
                cur["nic"][f"{host}/{f[0]}/{f[1]}"] = int(f[2])

    try:
        prev = json.load(open(STATE))
    except Exception:
        prev = None
    json.dump(cur, open(STATE, "w"))

    fields = [time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))]
    verdict = "OK"
    rates, tile_masks = {}, {}
    dt = now - prev["t"] if prev else 0
    for b, label in (("m", "master"), ("s", "slave")):
        v = cur["boards"].get(b)
        if v is None:
            fields.append(f"{label}=NOREPLY")
            verdict = "NOREPLY"
            continue
        r = dict(zip(REGS, v))
        tile_masks[b] = r.get(0x0420)
        pv = (prev or {}).get("boards", {}).get(b) if prev else None
        fps = (r[0x042C] - dict(zip(REGS, pv))[0x042C]) % 2**32 / dt if pv and dt > 0 else -1
        if pv is not None and fps < 100 and verdict == "OK":
            verdict = "NOREADOUT"
        fields.append(f"{label}_frame={r[0x042C]} {label}_fps={fps:.0f} {label}_rxvalid={r[0x0421]:#010x} "
                      f"{label}_align={r[0x0426]:#010x} {label}_link={r[0x042A]:#010x} {label}_linkcnt={r[0x042D]:#010x} "
                      f"{label}_linkerr={r[0x042E] & 0xFFFF} {label}_cmac=" +
                      ",".join(f"{r[a]:#x}" for a in (0x0120, 0x0130, 0x0140, 0x0150)))
    for host, ifs in PORTS.items():
        for i in ifs:
            k = f"{host}/{i}"
            c = {n: cur["nic"].get(f"{k}/{n}") for n in NIC_KEYS}
            p = {n: (prev or {}).get("nic", {}).get(f"{k}/{n}") for n in NIC_KEYS} if prev else {}
            short = f"{host.replace('igx-daq', 'igx')}.{i[-1]}"
            if None in c.values():
                fields.append(f"{short}=NOREPLY")
                continue
            if prev and None not in p.values() and dt > 0:
                gbps = (c["rx_bytes_phy"] - p["rx_bytes_phy"]) * 8 / dt / 1e9
                pps = (c["rx_packets_phy"] - p["rx_packets_phy"]) / dt
                disc = (c["rx_discards_phy"] - p["rx_discards_phy"]) / dt
                bc = (c["rx_vport_broadcast_packets"] - p["rx_vport_broadcast_packets"]) / dt
                fields.append(f"{short}_gbps={gbps:.1f} {short}_kpps={pps / 1e3:.0f} {short}_disc_kps={disc / 1e3:.0f} "
                              f"{short}_bcast_ps={bc:.1f}")
                rates[short] = (gbps, pps / 1e3, disc / 1e3)
                if pps < 1000 and verdict == "OK":
                    verdict = "STALL"
    enabled = None
    if len(tile_masks) == 2 and None not in tile_masks.values():
        enabled = sum(bin(~m & ALL_TILES).count("1") for m in tile_masks.values())
    if verdict == "OK":
        verdict = classify_rates(rates, enabled) or "OK"
    fails = [p for p in pings if p.endswith(":0")]
    fields.append("ping=" + ("all_ok" if pings and not fails else ("FAIL:" + ",".join(p[:-2] for p in fails)
                                                                    if pings else "none")))
    if enabled is not None:
        fields.append(f"tiles={enabled}")
    if not prev:
        verdict = "FIRST"
    fields.insert(1, verdict)
    with open(os.path.join(LOGDIR, time.strftime("%Y%m%d", time.localtime(now)) + ".log"), "a") as f:
        f.write(" ".join(fields) + "\n")


if __name__ == "__main__":
    main()
