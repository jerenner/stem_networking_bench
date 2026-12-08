#!/usr/bin/env python3
"""Write a site's host addresses into a supervisor YAML (camera jump host, slave-board SSH host).

    python3 scripts/site_supervisor_config.py SUPERVISOR.yaml [--site site.json] [--out NEW.yaml]

Text edit, so comments and the camera credentials in the file stay as they are (never printed). Changes only:
  instrument.readonly.camera.jump_host: host / user / port   <- site camera_head.jump
  instrument.doeels.boards[*].ssh_host                       <- address of the host cabled to that board
Without --out the file is rewritten in place (a .bak copy is kept). Restart the supervisor afterwards.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import doeels_site  # noqa: E402


def rewrite(text: str, site: doeels_site.Site) -> tuple[str, list[str]]:
    jump = site.camera_jump()
    lines, out, changes = text.splitlines(keepends=True), [], []
    in_jump, jump_indent = False, 0
    for line in lines:
        stripped = line.lstrip()
        indent = len(line) - len(stripped)
        if stripped.startswith("jump_host:"):
            in_jump, jump_indent = True, indent
        elif in_jump and stripped and indent <= jump_indent:
            in_jump = False
        if in_jump:
            for key in ("host", "user", "port"):
                m = re.match(rf"(\s*{key}:\s*)(\"[^\"]*\"|\S+)(.*)", line)
                if m and key in jump:
                    value = str(jump[key]) if key == "port" else f'"{jump[key]}"'
                    if m.group(2) != value:
                        changes.append(f"camera jump_host {key}: {m.group(2)} -> {value}")
                    line = m.group(1) + value + m.group(3) + ("\n" if line.endswith("\n") else "")
        m = re.search(r'name:\s*(master|slave),\s*ip:\s*"[^"]+",\s*ssh_host:\s*"([^"]+)"', line)
        if m:
            host_key = site.boards[m.group(1)]["host"]
            address = site.address(host_key)
            if m.group(2) != address:
                changes.append(f"{m.group(1)} board ssh_host: {m.group(2)} -> {address}")
                line = line.replace(f'ssh_host: "{m.group(2)}"', f'ssh_host: "{address}"')
        out.append(line)
    return "".join(out), changes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("supervisor_yaml")
    ap.add_argument("--site")
    ap.add_argument("--out")
    o = ap.parse_args()
    site = doeels_site.load(o.site)
    path = Path(o.supervisor_yaml).expanduser()
    text, changes = rewrite(path.read_text(), site)
    if not changes:
        print("no change needed")
        return
    target = Path(o.out).expanduser() if o.out else path
    if not o.out:
        shutil.copy2(path, str(path) + ".bak")
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as stream:
        stream.write(text)
    print("\n".join(changes))
    print(f"written {target}" + ("" if o.out else f" (previous: {path}.bak)"))


if __name__ == "__main__":
    main()
