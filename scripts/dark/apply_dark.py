#!/usr/bin/env python3
"""Apply a dark from the archive to ONE receiver: copy it to that receiver's host if needed, then one minimal, verified restart.

The dark archive and the Take-dark helper live on the dark host of the site file (igx-daq2). The GUI's dark buttons act on that
receiver only. For another receiver (igx-daq) this script does what was done by hand on 2026-11-02:

  1. take the newest (or --stamp) dark_<stamp>.h5 of the archive on the dark host,
  2. copy it to the same archive path on the target host and compare the md5 sums,
  3. stage ONLY processor.subtract_dark_frame/dark_frame_path/dark_frame_dataset (and, with --tiles-from-masks, the expected
     tiles of the two boards' masks), check that nothing else is staged, restart, wait for the new values,
  4. set the thinned stream stage to dark_subtracted (live).

usage: python3 scripts/dark/apply_dark.py [--site site.json] [--target aux] [--stamp 20261102_184835] [--tiles-from-masks] [--yes]
  --target is a host key of the site file (rx = the supervisor host; aux = the other IGX). The control endpoint is that host's
  address with the site's supervisor control port. Needs pyzmq. A dark is only valid while the FPGA boards were not restarted,
  resynced or re-aligned since it was taken.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fpga"))
import doeels_site  # noqa: E402
import receiver_ops  # noqa: E402
import site_ops  # noqa: E402
import tile_ids  # noqa: E402


def newest_dark(site, run_on=site_ops.run_on) -> str:
    key, opts = site.dark["host"], site.dark_options()
    out = run_on(site, key, f"cd {opts['archive_dir']} && ls -1t dark_*.h5 | head -n 1").stdout.split()
    if not out:
        raise RuntimeError(f"no dark_*.h5 in {opts['archive_dir']} on {key}")
    return out[0]


def copy_dark(site, name: str, target: str, run_on=site_ops.run_on, log=print) -> None:
    """Copy archive/name from the dark host to the same path on `target` and compare md5 sums (no-op for the dark host)."""
    key, opts = site.dark["host"], site.dark_options()
    archive = opts["archive_dir"]
    if target == key:
        return
    run = run_on(site, key, f"scp -p -q {archive}/{shlex.quote(name)} {site.ssh(target)}:{archive}/", timeout=300)
    if run.returncode != 0:
        raise RuntimeError(f"copy to {target} failed: {run.stderr.strip()[-200:]}")
    sums = [run_on(site, k, f"md5sum {archive}/{shlex.quote(name)} | cut -c1-32").stdout.strip() for k in (key, target)]
    if not sums[0] or sums[0] != sums[1]:
        raise RuntimeError(f"md5 differs after the copy: {key} {sums[0]!r} / {target} {sums[1]!r}")
    log(f"copied {name} to {target}, md5 {sums[0]} on both")


def tiles_from_masks(site, board_ops=site_ops.board_ops) -> list[int]:
    masks = {b: board_ops(site, b, "read:0x0420")[0] & tile_ids.ALL_TILES for b in ("master", "slave")}
    return tile_ids.expected_tile_ids(masks["master"], masks["slave"])


def zmq_control_call(endpoint: str, timeout_ms: int = 10000):
    import zmq

    def call(request: dict) -> dict:
        socket = zmq.Context.instance().socket(zmq.REQ)
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
        try:
            socket.connect(endpoint)
            socket.send_json(request)
            return socket.recv_json()
        finally:
            socket.close()
    return call


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--site")
    ap.add_argument("--target", default="aux", help="host key of the receiver to update (default aux)")
    ap.add_argument("--stamp", help="dark stamp, e.g. 20261102_184835 (default: the newest in the archive)")
    ap.add_argument("--tiles-from-masks", action="store_true", help="also set expected_tile_ids from the boards' masks")
    ap.add_argument("--yes", action="store_true", help="do not ask")
    o = ap.parse_args(argv)
    site = doeels_site.load(o.site)
    if o.target not in site.hosts:
        sys.exit(f"--target must be one of {sorted(site.hosts)}")
    opts = site.dark_options()
    name = f"dark_{o.stamp}.h5" if o.stamp else newest_dark(site)
    endpoint = f"tcp://{site.address(o.target)}:{site.supervisor['control_port']}"
    tiles = tiles_from_masks(site) if o.tiles_from_masks else None
    container_path = f"{opts['container_dir'].rstrip('/')}/{name}"
    print(f"dark {name} -> receiver on '{o.target}' ({endpoint})")
    print(f"  dark settings: subtract_dark_frame=true, dark_frame_path={container_path}, dataset=/processed")
    print(f"  expected tiles: {len(tiles) if tiles else 'unchanged'}; the receiver restarts for about a minute")
    if not o.yes:
        try:
            answer = input("proceed? [y/N] ").strip().lower()
        except EOFError:  # no terminal: never proceed by accident
            answer = ""
        if answer != "y":
            print("cancelled, nothing changed")
            return 1
    copy_dark(site, name, o.target)
    state = receiver_ops.apply_dark(zmq_control_call(endpoint), container_path, tiles)
    eff = state.get("effective_config", {})
    print(f"now: subtract_dark_frame={eff.get('processor', {}).get('subtract_dark_frame')} "
          f"path={eff.get('processor', {}).get('dark_frame_path')} tiles={len(eff.get('stem_rx', {}).get('expected_tile_ids', []))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
