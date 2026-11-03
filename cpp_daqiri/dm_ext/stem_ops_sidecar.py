#!/usr/bin/env python3
"""Operations sidecar for the DM palette (plain Python on the Mac, NOT inside DigitalMicrograph).

DM stays thin: the palette queues "ops.*" commands, the DM viewer forwards them to this REP service, which runs the
multi-step logic with the SAME helpers as the Qt GUI (scripts/receiver_ops.py, scripts/tile_ids.py, scripts/fpga/site_ops.py)
against ONE OR MORE receivers. Nothing here changes the receivers' or the instrument service's code.

Protocol (REQ/REP JSON on --listen, default tcp://127.0.0.1:15600):
  {"command":"ops.status"}                       -> aggregated get_state of every receiver (read only)
  {"command":"ops.plan_masks"}                   -> read both boards' 0x0420/0x0421, say what the automatic mask WOULD be (read only)
  {"command":"ops.set_stage","stage":S}          -> set_runtime thinned_stream.processing_stage on every receiver
  {"command":"ops.apply_dark","path":P}          -> minimal stage+restart (dark) then stage dark_subtracted, per receiver, one by one
  {"command":"ops.latest_dark"}                  -> newest dark_*.h5 name in the archive on the dark host (read only)
  {"command":"ops.apply_dark","name":"dark_<stamp>.h5"}  -> same, but first copies that archive dark to every other receiver host (md5-checked)
  {"command":"ops.sync_tiles"}                   -> receivers expect exactly the tiles unmasked on the boards (restarts receivers)
  {"command":"ops.bringup","mask":"0x03f00000"}  -> runs scripts/fpga/tlbbtc_full_bringup.py (ping check, resync, mask, FIFO restart) and streams its log
  {"command":"ops.abort"}                        -> ask a running operation to stop at its next step boundary
Operations that change anything run in a worker thread; replies are immediate ({"ok":true,"started":name}) and progress is
read with ops.status ("operation": state, step, log tail). One operation at a time.

Safety: read-only commands never write. Writing commands need allow_write=True (flag --allow-write); without it they are refused
with a clear message, so a test session can never restart a receiver by accident.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("scripts", os.path.join("scripts", "fpga"), os.path.join("scripts", "dark")):
    candidate = os.path.abspath(os.path.join(HERE, "..", "..", sub))
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import receiver_ops  # noqa: E402
import tile_ids  # noqa: E402

STAGES = ("raw", "dark_subtracted", "dark_blr", "corrected", "thresholded")
WRITE_COMMANDS = ("ops.set_stage", "ops.apply_dark", "ops.sync_tiles", "ops.bringup")
BRINGUP_SCRIPT = os.path.abspath(os.path.join(HERE, "..", "..", "scripts", "fpga", "tlbbtc_full_bringup.py"))


class Operation:
    def __init__(self, name):
        self.name, self.state, self.step, self.error = name, "running", "", ""
        self.log, self.abort = [], False
        self.started = time.time()

    def add(self, text):
        self.log.append(f"{time.strftime('%H:%M:%S')} {text}")
        self.step = text

    def view(self):
        return {"name": self.name, "state": self.state, "step": self.step, "error": self.error, "log": self.log[-12:]}


class OpsService:
    """receivers: {"rx": control_call, "aux": control_call}; read_regs(board) -> {"0x0420": int, "0x0421": int}."""

    def __init__(self, receivers, read_regs, allow_write=False, container_dark_dir="/data/darks",
                 sleep=time.sleep, run_async=True, bringup_runner=None, site_path=None, dark_tools=None):
        self.receivers, self.read_regs, self.allow_write = dict(receivers), read_regs, allow_write
        self.container_dark_dir, self.sleep, self.run_async = container_dark_dir, sleep, run_async
        self.dark_tools = dark_tools  # (newest() -> name, copy(name, host_key)) or None
        self.bringup_runner, self.site_path = bringup_runner or run_script_lines, site_path
        self.operation, self._cache, self.use_cache = None, None, False
        self._lock = threading.Lock()

    # -- read only ---------------------------------------------------------------------------------------------------
    def _call(self, name, request):
        try:
            return self.receivers[name](request)
        except Exception as error:  # a receiver that is down must not hide the others
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}

    def status(self):
        out = {}
        for name in self.receivers:
            state = self._call(name, {"command": "get_state"})
            if not state.get("ok"):
                out[name] = {"online": False, "error": state.get("error", "no reply")}
                continue
            thinned, acq = state.get("thinned_stream", {}), state.get("acquisition", {})
            eff = state.get("effective_config", {})
            out[name] = {"online": True, "running": bool(acq.get("running")),
                         "lifecycle": state.get("supervisor", {}).get("state", "?"),
                         "stage": thinned.get("processing_stage"), "refresh_hz": thinned.get("total_refresh_hz"),
                         "dark": bool(eff.get("processor", {}).get("subtract_dark_frame")),
                         "dark_path": eff.get("processor", {}).get("dark_frame_path"),
                         "tiles": len(eff.get("stem_rx", {}).get("expected_tile_ids", []) or [])}
        op = self.operation.view() if self.operation else {"name": "", "state": "idle", "step": "", "error": "", "log": []}
        return {"ok": True, "receivers": out, "operation": op, "allow_write": self.allow_write}

    def refresh_cache(self):
        self._cache = self.status()

    def status_cached(self):
        """What the DM palette polls every 2 s: the last background refresh (a dead receiver must not stall the palette),
        with the live operation record. Falls back to a live read before the first refresh."""
        if self._cache is None:
            self.refresh_cache()
        fresh = dict(self._cache)
        fresh["operation"] = self.operation.view() if self.operation else fresh["operation"]
        fresh["allow_write"] = self.allow_write
        return fresh

    def plan_masks(self):
        regs = {board: self.read_regs(board) for board in ("master", "slave")}
        masks = {b: r["0x0420"] & tile_ids.ALL_TILES for b, r in regs.items()}
        valid = {b: r["0x0421"] for b, r in regs.items()}
        plan = tile_ids.discover_masks(0, valid)  # base mask 0 = the GUI default; every unlocked tile gets masked
        return {"ok": True, "current": {b: f"{m:#010x}" for b, m in masks.items()},
                "rx_valid": {b: f"{v:#010x}" for b, v in valid.items()},
                "automatic": {b: f"{m:#010x}" for b, m in plan.items()},
                "expected_tiles": len(tile_ids.expected_tile_ids(plan["master"], plan["slave"]))}

    # -- writing operations ----------------------------------------------------------------------------------------------
    def _start(self, name, body):
        if not self.allow_write:
            return {"ok": False, "error": "this sidecar was started read-only (no --allow-write); nothing was changed"}
        with self._lock:
            if self.operation and self.operation.state == "running":
                return {"ok": False, "error": f"operation '{self.operation.name}' is still running"}
            op = self.operation = Operation(name)

        def work():
            try:
                body(op)
                op.state = "aborted" if op.abort else "done"
            except Exception as error:
                op.state, op.error = "failed", str(error)
                op.add(f"FAILED: {error}")

        if self.run_async:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()
        return {"ok": True, "started": name}

    def set_stage(self, stage):
        if stage not in STAGES:
            return {"ok": False, "error": f"stage must be one of {', '.join(STAGES)}"}

        def body(op):
            for name in self.receivers:
                reply = self._call(name, {"command": "set_runtime", "thinned_stream": {"processing_stage": stage}})
                op.add(f"{name}: stage {stage}" if reply.get("ok") else f"{name}: REJECTED {reply.get('error')}")
                if not reply.get("ok"):
                    raise RuntimeError(f"{name} rejected stage {stage}: {reply.get('error')}")
        return self._start("set_stage", body)

    def latest_dark(self):
        if not self.dark_tools:
            return {"ok": False, "error": "no site/dark tools configured"}
        return {"ok": True, "name": self.dark_tools[0]()}

    def apply_dark_named(self, name):
        """Archive dark by name: copy it to every receiver host first, then apply on all (needs dark_tools)."""
        name = str(name).strip()
        if not self.dark_tools:
            return {"ok": False, "error": "no site/dark tools configured"}
        if not re.fullmatch(r"dark_[0-9A-Za-z_\-]+\.h5", name):
            return {"ok": False, "error": "dark name must look like dark_<stamp>.h5"}
        path = f"{self.container_dark_dir}/{name}"

        def body(op):
            for host in self.receivers:
                op.add(f"{host}: copying {name}")
                self.dark_tools[1](name, host)
            for host, call in self.receivers.items():
                if op.abort:
                    op.add("aborted before " + host)
                    return
                op.add(f"{host}: applying dark {path}")
                receiver_ops.apply_dark(call, path, log=lambda t, n=host: op.add(f"{n}: {t}"), sleep=self.sleep)
        return self._start("apply_dark", body)

    def apply_dark(self, path):
        path = str(path).strip()
        if not path.startswith(self.container_dark_dir + "/") or not path.endswith(".h5") or ".." in path:
            return {"ok": False, "error": f"dark path must be a .h5 inside the container, under {self.container_dark_dir}/"}

        def body(op):
            for name, call in self.receivers.items():  # one receiver at a time: never leave both restarting
                if op.abort:
                    op.add("aborted before " + name)
                    return
                op.add(f"{name}: applying dark {path}")
                receiver_ops.apply_dark(call, path, log=lambda t, n=name: op.add(f"{n}: {t}"), sleep=self.sleep)
        return self._start("apply_dark", body)

    def sync_tiles(self):
        def body(op):
            for name, call in self.receivers.items():
                if op.abort:
                    op.add("aborted before " + name)
                    return
                tile_ids.sync_receiver_tiles(lambda board: self.read_regs(board)["0x0420"], call,
                                             log=lambda t, n=name: op.add(f"{n}: {t}"), sleep=self.sleep)
        return self._start("sync_tiles", body)

    def bringup(self, mask):
        mask = str(mask).strip()
        try:
            if not 0 <= int(mask, 0) <= tile_ids.ALL_TILES:
                raise ValueError
        except ValueError:
            return {"ok": False, "error": f"mask {mask!r} is not a number in 0..0x3fffffff"}

        def body(op):
            argv = [sys.executable, BRINGUP_SCRIPT, "--mask", mask] + (["--site", self.site_path] if self.site_path else [])
            op.add("full bring-up (no alignment): " + " ".join(argv[1:]))
            code = self.bringup_runner(argv, op.add, lambda: op.abort)
            if code != 0:
                raise RuntimeError(f"bring-up script ended with exit code {code}" + (" (aborted)" if op.abort else ""))
            op.add("bring-up finished; frame alignment still needs the Qt GUI 'Align frames' (needs bursts)")
        return self._start("bringup", body)

    def abort(self):
        if self.operation and self.operation.state == "running":
            self.operation.abort = True
            return {"ok": True, "message": "abort requested; stops at the next step boundary"}
        return {"ok": True, "message": "no operation running"}

    def handle(self, request):
        command = request.get("command", "") if isinstance(request, dict) else ""
        try:
            if command == "ops.status":
                return self.status_cached() if self.use_cache else self.status()
            if command == "ops.plan_masks":
                return self.plan_masks()
            if command == "ops.set_stage":
                return self.set_stage(request.get("stage", ""))
            if command == "ops.latest_dark":
                return self.latest_dark()
            if command == "ops.apply_dark":
                if request.get("name"):
                    return self.apply_dark_named(request["name"])
                return self.apply_dark(request.get("path", ""))
            if command == "ops.sync_tiles":
                return self.sync_tiles()
            if command == "ops.bringup":
                return self.bringup(request.get("mask", "0x03f00000"))
            if command == "ops.abort":
                return self.abort()
        except Exception as error:
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}
        return {"ok": False, "error": f"unknown ops command {command!r}"}


def run_script_lines(argv, emit, should_abort):
    """Run argv, feed every output line to emit(); terminate the child if should_abort() turns true. Returns the exit code."""
    import subprocess
    proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        emit(line.rstrip())
        if should_abort():
            proc.terminate()
            break
    return proc.wait()


def zmq_control_call(endpoint, timeout_ms=3000):
    import zmq

    def call(request):
        sock = zmq.Context.instance().socket(zmq.REQ)
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
        sock.setsockopt(zmq.SNDTIMEO, 1000)
        try:
            sock.connect(endpoint)
            sock.send_json(request)
            return sock.recv_json()
        finally:
            sock.close()
    return call


def site_dark_tools(site):
    """(newest, copy) bound to the site's dark host; copy_dark checks md5 and is a no-op for the dark host itself."""
    import apply_dark as ad
    return (lambda: ad.newest_dark(site)), (lambda name, host: ad.copy_dark(site, name, host))


def site_read_regs(site):
    import site_ops

    def read(board):
        return site_ops.board_ops(site, board, "status")[0]
    return read


def serve(service, listen):
    import zmq
    service.use_cache = True

    def refresher():
        while True:
            try:
                service.refresh_cache()
            except Exception as error:
                print("status refresh failed:", error, flush=True)
            time.sleep(2.0)
    threading.Thread(target=refresher, daemon=True).start()
    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(listen)
    print(f"ops sidecar listening on {listen}; writes {'ENABLED' if service.allow_write else 'disabled (read-only)'}", flush=True)
    while True:
        request = sock.recv_json()
        sock.send_json(service.handle(request))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--listen", default="tcp://127.0.0.1:15600")
    parser.add_argument("--receiver", action="append", metavar="NAME=ENDPOINT",
                        help="supervisor control endpoint per receiver (default rx=tcp://127.0.0.1:15557 aux=tcp://127.0.0.1:15567)")
    parser.add_argument("--site", help="site JSON for board access (default: scripts/doeels_site.py default)")
    parser.add_argument("--allow-write", action="store_true", help="permit set_stage / apply_dark / sync_tiles")
    args = parser.parse_args(argv)
    pairs = args.receiver or ["rx=tcp://127.0.0.1:15557", "aux=tcp://127.0.0.1:15567"]
    receivers = {}
    for item in pairs:
        name, _, endpoint = item.partition("=")
        receivers[name] = zmq_control_call(endpoint)
    import doeels_site
    site = doeels_site.load(args.site)
    serve(OpsService(receivers, site_read_regs(site), allow_write=args.allow_write, site_path=args.site, dark_tools=site_dark_tools(site)), args.listen)


if __name__ == "__main__":
    main()
