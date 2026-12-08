#!/usr/bin/env python3
"""TLBBTC (HTG-940) board slow control for the GUI "FPGA boards" tab; stdlib only.

The GUI pipes this file over SSH to the host that has the board's 1G slow-control cable
(master 192.168.1.128 on igx-daq2, slave 192.168.1.129 on igx-daq since 2026-10-29), so nothing
needs to be installed there:
  ssh igx-daq2 python3 - 192.168.1.128 status < board_ctl.py
  python3 board_ctl.py <board ip> <op> [<op> ...]

ops (applied in order):
  status              read the status registers (returned as {"0x0420": value, ...})
  read:ADDR           raw read
  write:ADDR:VALUE    raw write
  mask:VALUE          tile disable mask 0x0420 (bit i = tile i ignored)
  coarse:N            coarse align: drop N samples (0-8191) on all tiles at the next frame boundary, then
                      frame 0 (0x0429 + 0x0426 bit 2); RELATIVE (repeat = shift again); restarts frame numbering
  restart             synchronized deskew FIFO restart of all tiles (0x0426 bit 0, keeps auto_restart)
  link:on|off|sync|clear   master/slave frame link 0x042A (on/off = master drives the line,
                      sync = slave loads the master frame number, clear = reset counters)
  cmacreset           pulse 0x0110 bit 1 (CMAC + network layer reset of 100GE port 0)
Prints one JSON line: {"ok": true, "results": [...]} or {"ok": false, "error": "..."}.
Protocol as jesd_regs.py: UDP 21315, 16-byte header + big-endian addr/data, addr bit 31 = read;
replies come back to port 21315, so only one process per host can talk to the boards at a time.
"""
import json
import socket
import struct
import sys
import time

PORT = 21315
STATUS_REGS = [0x0420, 0x0421, 0x0422, 0x0424, 0x0425, 0x0426, 0x0427, 0x0428, 0x0429, 0x042A, 0x042B,
               0x042C, 0x042D, 0x042E, 0x042F, 0x0120, 0x0130, 0x0140, 0x0150]


def access(sock, host, addr, data=None, attempts=20, timeout=0.3):
    a = addr if data is not None else addr | 0x80000000
    pkt = b"\x00" * 16 + struct.pack(">II", a, data or 0)
    sock.settimeout(timeout)
    for _ in range(attempts):
        sock.sendto(pkt, (host, PORT))
        try:
            while True:
                rx, _ = sock.recvfrom(1024)
                if len(rx) >= 24 and rx[0:8] == b">TLBBTC<":
                    raddr, rdata = struct.unpack(">II", rx[16:24])
                    if raddr == a:
                        return rdata
        except socket.timeout:
            continue
    raise RuntimeError(f"board {host} did not answer {'write' if data is not None else 'read'} {addr:#06x}")


def open_socket():
    # the liveness logger uses the same port once a minute for ~1 s: wait for it
    for _ in range(40):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("", PORT))
            return sock
        except OSError:
            sock.close()
            time.sleep(0.25)
    raise RuntimeError(f"UDP port {PORT} busy on {socket.gethostname()}")


def run(host, ops):
    sock = open_socket()
    results = []
    for op in ops:
        name, _, arg = op.partition(":")
        if name == "status":
            results.append({f"{a:#06x}": access(sock, host, a) for a in STATUS_REGS})
        elif name == "read":
            results.append(access(sock, host, int(arg, 0)))
        elif name == "write":
            addr, value = (int(x, 0) for x in arg.split(":"))
            access(sock, host, addr, value)
            results.append(access(sock, host, addr))
        elif name == "mask":
            access(sock, host, 0x0420, int(arg, 0) & 0x3FFFFFFF)
            results.append(access(sock, host, 0x0420))
        elif name == "restart":
            c = access(sock, host, 0x0426)
            access(sock, host, 0x0426, (c & 0x2) | 0x1)
            results.append(c >> 16)
        elif name == "coarse":
            n = int(arg, 0)
            if not 0 <= n <= 8191:
                raise ValueError("coarse must be 0-8191 samples")
            c = access(sock, host, 0x0426)
            access(sock, host, 0x0429, n)
            access(sock, host, 0x0426, (c & 0x2) | 0x4)
            deadline = time.monotonic() + 5
            while True:  # busy bit 10 until the drop is done; done bit 11
                c = access(sock, host, 0x0426)
                if not c >> 10 & 1 and c >> 11 & 1:
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError(f"coarse not done after 5 s (0x0426 = {c:#010x})")
                time.sleep(0.05)
            results.append(c)
        elif name == "link":
            c = access(sock, host, 0x042A)
            value = {"on": 1, "off": 0, "sync": (c & 1) | 0x2, "clear": (c & 1) | 0x4}[arg]
            access(sock, host, 0x042A, value)
            results.append(access(sock, host, 0x042A))
        elif name == "cmacreset":
            c = access(sock, host, 0x0110)
            access(sock, host, 0x0110, c | 2)
            access(sock, host, 0x0110, c & ~2)
            results.append(c)
        else:
            raise ValueError(f"unknown op {op}")
    return results


def main():
    try:
        print(json.dumps({"ok": True, "results": run(sys.argv[1], sys.argv[2:])}))
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}))
        sys.exit(1)


if __name__ == "__main__":
    main()
