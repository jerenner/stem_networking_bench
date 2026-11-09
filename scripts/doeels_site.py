#!/usr/bin/env python3
"""DoEELS / TLBBTC site description (site/*.json): every host, address and cable the GUI and scripts need.

Stdlib only, so the GUI on a laptop needs nothing extra. Default file: $DOEELS_SITE, else site/lbl_bench.json.

    python3 scripts/doeels_site.py [site.json]      # validate and print a summary
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT = REPO / "site" / "lbl_bench.json"
BOARDS = ("master", "slave")
_SSH = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9_.:-]*")
_IPV4 = re.compile(r"\d{1,3}(?:\.\d{1,3}){3}")


class Site:
    def __init__(self, data: dict, path: str = ""):
        self.data, self.path = data, path
        self.name = data.get("site", "")
        self.hosts = {k: v for k, v in data["hosts"].items() if not k.startswith("_")}
        for key, host in self.hosts.items():
            if not _SSH.fullmatch(host.get("ssh", "")) or not _SSH.fullmatch(host.get("address", "")):
                raise ValueError(f"hosts.{key}: needs valid 'ssh' (user@address) and 'address'")
        self.boards = {k: v for k, v in data["boards"].items() if not k.startswith("_")}
        if set(self.boards) != set(BOARDS):
            raise ValueError("boards must be exactly master and slave")
        for name, board in self.boards.items():
            if not _IPV4.fullmatch(board.get("ip", "")) or board.get("host") not in self.hosts:
                raise ValueError(f"boards.{name}: needs ip and a host from hosts")
        self.receivers = {k: v for k, v in data.get("receivers", {}).items() if not k.startswith("_")}
        for key in self.receivers:
            if key not in self.hosts:
                raise ValueError(f"receivers.{key} is not a host")
        supervisor = data["supervisor"]
        if supervisor.get("host") not in self.hosts:
            raise ValueError("supervisor.host must be a host from hosts")
        self.supervisor = supervisor
        self.dark = data.get("dark", {})
        if self.dark and self.dark.get("host") not in self.hosts:
            raise ValueError("dark.host must be a host from hosts")
        self.board_data_ips = data.get("board_data_ips", [])
        if not all(_IPV4.fullmatch(ip) for ip in self.board_data_ips):
            raise ValueError("board_data_ips must be IPv4 addresses")
        self.boards_in_use = tuple(data.get("boards_in_use", BOARDS))
        if "master" not in self.boards_in_use or not set(self.boards_in_use) <= set(BOARDS):
            raise ValueError("boards_in_use must be a list of master and/or slave and must contain master "
                             "(a slave without the master frame link is untested)")

    # ---- derived values --------------------------------------------------------------------------

    def ssh(self, host_key: str) -> str:
        return self.hosts[host_key]["ssh"]

    def address(self, host_key: str) -> str:
        return self.hosts[host_key]["address"]

    def endpoint(self, kind: str) -> str:
        port = self.supervisor["stream_port" if kind == "stream" else "control_port"]
        return f"tcp://{self.address(self.supervisor['host'])}:{port}"

    def board(self, name: str) -> tuple[str, str]:
        """(ssh target of the host cabled to the board, board IP)"""
        return self.ssh(self.boards[name]["host"]), self.boards[name]["ip"]

    def camera_jump(self) -> dict:
        """camera_head.jump: the computer cabled to the camera head (SSH jump host for the supervisor)."""
        jump = dict(self.data.get("camera_head", {}).get("jump", {}))
        if not _SSH.fullmatch(jump.get("host", "")) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", jump.get("user", "")):
            raise ValueError("camera_head.jump needs host and user (replace the placeholders in the site file)")
        return jump

    def power(self) -> dict | None:
        """power.netbooter {host, outlets, off_seconds, boot_wait_s}: AC switch for both HTG boards, or None."""
        nb = (self.data.get("power") or {}).get("netbooter")
        if not nb:
            return None
        if not _SSH.fullmatch(nb.get("host", "")):
            raise ValueError("power.netbooter.host must be a host name or address")
        outlets = [int(o) for o in nb.get("outlets", [1, 2])]
        return {"host": nb["host"], "outlets": outlets, "off_seconds": float(nb.get("off_seconds", 10)),
                "boot_wait_s": float(nb.get("boot_wait_s", 90)), "paths_wait_s": float(nb.get("paths_wait_s", 300)),
                "default_on": bool(nb.get("default_on", False)),
                # outlet of each board, e.g. {"master": 1, "slave": 2}; needed to power only the master
                "board_outlets": {k: int(v) for k, v in (nb.get("board_outlets") or {}).items()}}

    def data_ips(self, boards=BOARDS) -> list[str]:
        """board_data_ips of the given boards: the first half belongs to the master, the second to the slave."""
        half = len(self.board_data_ips) // 2
        ips = {"master": self.board_data_ips[:half], "slave": self.board_data_ips[half:]}
        return [ip for board in BOARDS if board in boards for ip in ips[board]]

    def daq_server_host(self) -> str | None:
        return (self.data.get("daq_server") or {}).get("host")

    def dark_options(self) -> dict:
        d = self.dark
        return {"host": self.ssh(d["host"]), "repo": d["repo"], "archive_dir": d["archive_dir"],
                "container_dir": d["container_dir"]}

    def is_local(self, host_key: str) -> bool:
        """True when running on that host (scripts then skip ssh)."""
        address = self.address(host_key)
        names = {socket.gethostname(), socket.getfqdn()}
        return address in names or address.split(".")[0] == socket.gethostname().split(".")[0]


def load(path: str | os.PathLike | None = None) -> Site:
    path = Path(path or os.environ.get("DOEELS_SITE") or DEFAULT).expanduser()
    with open(path) as stream:
        return Site(json.load(stream), str(path))


if __name__ == "__main__":
    site = load(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"site {site.name!r} from {site.path}")
    print(f"  supervisor  {site.endpoint('control')} (stream {site.endpoint('stream')})")
    for name in BOARDS:
        host, ip = site.board(name)
        print(f"  {name:6s}      board {ip} via {host}")
    print(f"  dark host   {site.dark_options()['host']}")
    print(f"  DAQ server  {site.daq_server_host()}")
    camera = site.data.get("camera_head", {})
    print(f"  camera head {camera.get('user')}@{camera.get('address')} via {camera.get('jump', {}).get('user')}@"
          f"{camera.get('jump', {}).get('host')}")
