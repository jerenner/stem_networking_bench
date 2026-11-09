#!/usr/bin/env python3
"""Post-power-cycle bring-up of both HTG-940 boards (any host of the site); the GUI "Full bring-up" without alignment.

usage: tlbbtc_full_bringup.py [--mask 0x03f00000] [--wait 240] [--site site.json]
  (--master-only or site "boards_in_use": ["master"]: every step below skips the slave)
  1. wait until every receiver-port -> board-port path answers ping (boards ARP-learn the receivers before any data)
  2. mask all tiles on both boards
  3. ADC resync, up to 3 tries until every enabled tile has rx_valid on both boards:
     the supervisor's instrument service (detector.resync; needs pyzmq here) or, if the site file names a
     daq_server host, the legacy stem4d_server's thermallimit 0 + resync_once 30
  4. apply the tile mask
  5. synchronized FIFO restart of both boards, master frame link on, slave loads the master frame number, clear counters
Frame alignment afterwards: GUI "Align frames" (needs the receiver's bursts).
"""
import argparse
import json
import subprocess
import sys
import time

import site_ops
import tlbbtc_coarse
from tlbbtc_coarse import ops, show

ALL = 0x3FFFFFFF


def log(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def ping_paths(site, boards):
    fails = []
    targets = " ".join(site.data_ips(boards))
    for key, receiver in site.receivers.items():
        command = (f"for d in {' '.join(receiver['ports'])}; do s=$(ip -4 -o addr show $d | grep -o '192.168.3.[0-9]*' "
                   f"| head -1); for t in {targets}; do (ping -c3 -i0.2 -W1 -I $s $t >/dev/null 2>&1 && echo ok "
                   f"|| echo FAIL $s $t) & done; done; wait")
        out = site_ops.run_on(site, key, command, timeout=60).stdout
        fails += [f"{key}: {line[5:]}" for line in out.splitlines() if line.startswith("FAIL")]
    return fails


def legacy_daq_server(site, command, wait):
    shell = f"echo '{command}' | nc -q {wait} localhost 42003"
    host = site.daq_server_host()
    argv = ["bash", "-c", shell] if host in ("", "localhost") else ["ssh", "-o", "BatchMode=yes", host, shell]
    subprocess.run(argv, capture_output=True, timeout=wait + 60, check=True)


def service_resync(site):
    try:
        import zmq
    except ImportError:
        sys.exit("ADC resync through the supervisor needs pyzmq here (python3 -m pip install --user pyzmq)")
    socket = zmq.Context.instance().socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 5000)
    socket.connect(site.endpoint("control"))

    def call(request):
        socket.send_json(request)
        return socket.recv_json()

    reply = call({"command": "detector.resync"})
    if not reply.get("ok"):
        sys.exit(f"ABORT: detector.resync refused: {reply.get('error')}")
    deadline = time.monotonic() + 180
    while True:
        time.sleep(1.0)
        operation = call({"command": "get_state"}).get("instrument", {}).get("operation", {})
        if operation.get("state") != "running":
            break
        if time.monotonic() > deadline:
            sys.exit("ABORT: ADC resync still running after 180 s")
    socket.close()
    log(f"3. instrument service: ADC resync {operation.get('state')} {operation.get('error', '')}".rstrip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mask", default="0x03f00000")
    ap.add_argument("--wait", type=int, default=240, help="seconds to wait for all ping paths")
    ap.add_argument("--site", help="site file (default $DOEELS_SITE or site/lbl_bench.json)")
    ap.add_argument("--master-only", action="store_true",
                    help="slave HTG not in use (also: site file boards_in_use): no slave slow control, ping, "
                    "lock check or frame-link sync; the bottom half of the sensor stays empty")
    o = ap.parse_args()
    site = tlbbtc_coarse.use_site(o.site, o.master_only)
    BOARDS = tlbbtc_coarse.BOARDS
    if len(BOARDS) < 2:
        log("MASTER ONLY: slave not touched, bottom half of the frame will be empty; retake the dark")
    mask = int(o.mask, 0) & ALL

    deadline = time.monotonic() + o.wait
    while True:
        fails = ping_paths(site, BOARDS)
        if not fails:
            log("1. all ping paths answer")
            break
        if time.monotonic() > deadline:
            sys.exit(f"ABORT: paths still failing after {o.wait} s: {fails}")
        log(f"1. waiting for ping paths ({len(fails)} failing)")
        time.sleep(10)

    for board in BOARDS:
        ops(board, f"mask:{ALL:#x}")
    log("2. all tiles masked")
    legacy = site.daq_server_host() is not None
    if legacy:
        legacy_daq_server(site, "thermallimit 0", 3)
        log("3. DAQ server: thermallimit 0")
    for attempt in range(1, 4):
        log(f"3. ADC resync (try {attempt}, ~40 s) via " + ("legacy DAQ server" if legacy else "instrument service"))
        legacy_daq_server(site, "resync_once 30", 45) if legacy else service_resync(site)
        unlocked = {b: ~ops(b, "read:0x0421")[0] & ~mask & ALL for b in BOARDS}
        if not any(unlocked.values()):
            log("3. all enabled tiles locked on both boards")
            break
        log("3. not locked: " + ", ".join(f"{b} {v:#010x}" for b, v in unlocked.items() if v))
    else:
        sys.exit("ABORT: enabled tiles not locked after 3 resyncs (mask left at all tiles)")
    for board in BOARDS:
        ops(board, f"mask:{mask:#x}")
    log(f"4. mask {mask:#010x} applied")
    for board in BOARDS:
        ops(board, "restart")
    deadline = time.monotonic() + 15
    while any(ops(b, "read:0x0426")[0] >> 8 & 1 for b in BOARDS):
        if time.monotonic() > deadline:
            sys.exit("ABORT: restart still busy after 15 s")
        time.sleep(0.5)
    ops("master", "link:on")
    time.sleep(0.5)
    if "slave" in BOARDS:
        ops("slave", "link:sync")
    time.sleep(1.0)
    for board in BOARDS:
        ops(board, "link:clear")
    log("5. " + ("both boards restarted, master link on, slave synced" if "slave" in BOARDS
                 else "master restarted, link on (slave not in use)") + ", counters cleared")
    with open(tlbbtc_coarse.LOG, "a") as f:
        for board in BOARDS:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {board} RESET bring-up\n")
    time.sleep(2)
    show("after bring-up")


if __name__ == "__main__":
    main()
