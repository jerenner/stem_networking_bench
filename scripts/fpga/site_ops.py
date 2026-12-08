#!/usr/bin/env python3
"""Run commands and board_ctl.py operations on the hosts of a DoEELS site (scripts/doeels_site.py).

A command for the host this script runs on is executed locally; any other host is reached with `ssh <alias>`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import doeels_site  # noqa: E402

BOARD_CTL = Path(__file__).resolve().with_name("board_ctl.py")


def run_on(site: doeels_site.Site, host_key: str, command: str, stdin: str | None = None,
           timeout: float = 60) -> subprocess.CompletedProcess:
    if site.is_local(host_key):
        argv = ["bash", "-c", command]
    else:
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", site.ssh(host_key), command]
    # Without explicit input the child must NOT inherit our stdin: ssh would read (and swallow) whatever the caller types or pipes in.
    stdin_args = {"input": stdin} if stdin is not None else {"stdin": subprocess.DEVNULL}
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, **stdin_args)


def board_ops(site: doeels_site.Site, board: str, *operations: str, timeout: float = 60) -> list:
    """board_ctl.py operations on one board through the host cabled to it; RuntimeError with the board's error."""
    ip = site.boards[board]["ip"]
    run = run_on(site, site.boards[board]["host"], f"python3 - {ip} " + " ".join(operations),
                 stdin=BOARD_CTL.read_text(), timeout=timeout)
    lines = run.stdout.strip().splitlines()
    result = json.loads(lines[-1]) if lines else {"ok": False, "error": run.stderr.strip()[-300:] or "no output"}
    if not result.get("ok"):
        raise RuntimeError(f"{board}: {result.get('error')}")
    return result["results"]
