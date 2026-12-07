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
  {"command":"ops.take_dark","note":N,"keep_raw":B} -> Take dark on the first receiver, like the Qt GUI: arm one raw(_filtered) burst
                                                    per receiver, wait until written, restore the burst settings, build + archive
                                                    the dark on the dark host (ssh); result (summary, mismatches) in "operation"
  {"command":"ops.load_dark","name":"dark_<stamp>.h5"} -> copy to every receiver host, then load it on every receiver: at runtime
                                                    (no restart) when the receiver allows it, else stage + restart (Qt GUI semantics)
  {"command":"ops.capture_set","spec":"raw_filtered:3,corrected:3"} -> the Qt GUI's capture set on the first receiver (N bursts per
                                                    stage, flags switched on where a stage needs them, scripts/capture_set.py);
                                                    manifest saved in dm_ext/capture_sets/ and in <burst folder>/capture_sets on
                                                    the dark host (best effort); burst numbers per stage in "operation" result
  {"command":"ops.abort"}                        -> ask a running operation to stop at its next step boundary
Operations that change anything run in a worker thread; replies are immediate ({"ok":true,"started":name}) and progress is
read with ops.status ("operation": state, step, log tail). One operation at a time.

Safety: read-only commands never write. Writing commands need allow_write=True (flag --allow-write); without it they are refused
with a clear message, so a test session can never restart a receiver by accident.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import re
import shlex
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
for sub in ("scripts", os.path.join("scripts", "fpga"), os.path.join("scripts", "dark")):
    candidate = os.path.abspath(os.path.join(HERE, "..", "..", sub))
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import capture_set  # noqa: E402
import zlp_gain  # noqa: E402  (ZLP gain in force, stored in the dark metadata)
import receiver_ops  # noqa: E402
import tile_ids  # noqa: E402

STAGES = ("raw", "dark_subtracted", "dark_blr", "corrected", "thresholded")
WRITE_COMMANDS = ("ops.set_stage", "ops.apply_dark", "ops.sync_tiles", "ops.bringup", "ops.take_dark", "ops.load_dark",
                  "ops.capture_set")
MANIFEST_DIR = os.path.join(HERE, "capture_sets")
DARK_NAME = re.compile(r"dark_[0-9A-Za-z_\-]+\.h5")
BURST_KEYS = ("processing_stage", "filepath_template", "dataset_name", "buckets_per_capture", "capture_count",
              "rearm_after_write", "strict_complete", "threshold")  # the burst settings Take dark saves and restores


def take_dark_problem(state):
    """Why Take dark cannot start on this receiver state (same checks as the Qt GUI), or None."""
    if not state.get("ok"):
        return "receiver unreachable: {}".format(state.get("error", "no state"))
    burst = state.get("burst_writer") or {}
    running = (state.get("supervisor") or {}).get("acquisition_running", (state.get("acquisition") or {}).get("running"))
    if not running or not burst.get("capability_enabled", True):
        return "Acquisition must be running with the burst writer allocated."
    if burst.get("armed") or burst.get("busy"):
        return "A burst is armed or being written; wait or disarm it first."
    runtime = bool((state.get("processor_state") or {}).get("runtime_switchable"))
    if burst.get("output_float32") and not runtime:
        return ("The receiver's burst output is float and it has no float mode, so raw dark bursts would be refused. "
                "Switch to 'Dark acquisition' on the Mode tab (restarts the receiver with raw bursts), then Take dark again.")
    return None


def dark_summary(result):
    """The Qt GUI's text for a built dark (on_dark_result)."""
    text = (f"{result['container_path']}\n{result['frames_used']}/{result['frames_in_burst']} complete frames from "
            f"{result['source_burst']}, coverage {result['coverage']:.3f}\n"
            f"noise median {result['noise_median']:.2f}, p99 {result['noise_p99']:.1f}; blinkers {result['blinker_pixels']}")
    if "residual_median" in result:
        text += f"\ncheck vs {result['check_burst']}: residual {result['residual_median']:+.2f} +- {result['residual_noise']:.2f}"
    return text
BRINGUP_SCRIPT = os.path.abspath(os.path.join(HERE, "..", "..", "scripts", "fpga", "tlbbtc_full_bringup.py"))


def remote_burst_folder(options, template, sub="capture_sets"):
    """(dark host, host folder '<burst folder>/<sub>') or None: the burst folder is the directory of the burst file template
    (container path, e.g. /data); it maps to the host through the dark archive mount (host archive_dir <-> container_dir).
    Same rule as the Qt GUI's remote_burst_folder."""
    o = options or {}
    if not (o.get("host") and o.get("archive_dir") and o.get("container_dir")):
        return None
    burst_dir = os.path.dirname(str(template).strip()).rstrip("/") or "/data"
    host_parts = o["archive_dir"].rstrip("/").split("/")
    cont_parts = o["container_dir"].rstrip("/").split("/")
    while host_parts and cont_parts and host_parts[-1] == cont_parts[-1]:
        host_parts.pop()
        cont_parts.pop()
    host_mount, cont_mount = "/".join(host_parts), "/".join(cont_parts)
    if not cont_mount or not (burst_dir == cont_mount or burst_dir.startswith(cont_mount + "/")):
        return None
    return o["host"], f"{host_mount}{burst_dir[len(cont_mount):]}/{sub}"


def shell_path(path):
    """Quote a remote path but keep a leading ~/ expandable (the site's archive_dir is ~/jrenner/...)."""
    path = str(path)
    return "~/" + shlex.quote(path[2:]) if path.startswith("~/") else shlex.quote(path)


def burst_number_summary(manifest):
    return ", ".join(f"{e['stage']} {e['burst_numbers'][0]}-{e['burst_numbers'][-1]}" if e["burst_numbers"] else f"{e['stage']} ?"
                     for e in manifest["entries"])


class Operation:
    def __init__(self, name):
        self.name, self.state, self.step, self.error = name, "running", "", ""
        self.log, self.abort = [], False
        self.started = time.time()
        self.result = None  # operation-specific outcome (Take dark: the archived dark)

    def add(self, text):
        self.log.append(f"{time.strftime('%H:%M:%S')} {text}")
        self.step = text

    def view(self):
        return {"name": self.name, "state": self.state, "step": self.step, "error": self.error, "log": self.log[-12:],
                "result": self.result}


class OpsService:
    """receivers: {"rx": control_call, "aux": control_call}; read_regs(board) -> {"0x0420": int, "0x0421": int}."""

    def __init__(self, receivers, read_regs, allow_write=False, container_dark_dir="/data/darks",
                 sleep=time.sleep, run_async=True, bringup_runner=None, site_path=None, dark_tools=None,
                 dark_options=None, dark_runner=None, manifest_dir=MANIFEST_DIR):
        self.receivers, self.read_regs, self.allow_write = dict(receivers), read_regs, allow_write
        self.container_dark_dir, self.sleep, self.run_async = container_dark_dir, sleep, run_async
        self.dark_tools = dark_tools  # (newest() -> name, copy(name, host_key)) or None
        # Take dark: site dark options {"host","repo","archive_dir","container_dir"} and dark_runner(command, timeout) ->
        # object with .stdout/.stderr (ssh to the dark host); None = Take dark unavailable
        self.dark_options, self.dark_runner = dark_options, dark_runner
        self.manifest_dir = manifest_dir
        self.capture_timeout_s = 120.0  # capture set: per capture, as the Qt GUI
        self._dark_meta_cache = {}  # container path -> (meta or None, time looked up)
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
            dark_path = eff.get("processor", {}).get("dark_frame_path")
            meta, known = self.dark_meta(dark_path)
            out[name] = {"online": True, "running": bool(acq.get("running")),
                         "lifecycle": state.get("supervisor", {}).get("state", "?"),
                         "stage": thinned.get("processing_stage"), "refresh_hz": thinned.get("total_refresh_hz"),
                         "dark": bool(eff.get("processor", {}).get("subtract_dark_frame")),
                         "dark_path": eff.get("processor", {}).get("dark_frame_path"),
                         "tiles": len(eff.get("stem_rx", {}).get("expected_tile_ids", []) or []),
                         "runtime_switchable": bool((state.get("processor_state") or {}).get("runtime_switchable")),
                         "dark_meta_known": known,
                         "dark_mismatch": receiver_ops.dark_mismatches(meta, state) if known else []}
        op = self.operation.view() if self.operation else {"name": "", "state": "idle", "step": "", "error": "", "log": []}
        return {"ok": True, "receivers": out, "operation": op, "allow_write": self.allow_write}

    def dark_meta(self, container_path, retry_s=120.0):
        """(dark_meta, known) of a dark from the archive's index.jsonl on the dark host (Qt GUI _archived_dark_meta), cached
        per path; known False when there is no dark host, no record, or the host is unreachable (retried after retry_s)."""
        if not container_path or not self.dark_runner or not self.dark_options:
            return None, False
        cached = self._dark_meta_cache.get(container_path)
        if cached and (cached[0] is not None or time.time() - cached[1] < retry_s):
            return cached[0], cached[0] is not None
        name = os.path.basename(container_path)
        stamp = name[len("dark_"):-len(".h5")] if DARK_NAME.fullmatch(name) else name
        archive = self.dark_options["archive_dir"].rstrip("/")
        needle = '"stamp": "{}"'.format(stamp)
        meta = None
        try:
            run = self.dark_runner(f"grep -h {shlex.quote(needle)} {archive}/index.jsonl | tail -1", 30)
            line = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
            meta = json.loads(line).get("dark_meta") if line else None
        except Exception:
            meta = None
        self._dark_meta_cache[container_path] = (meta, time.time())
        return meta, meta is not None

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

    def _primary(self):
        name = next(iter(self.receivers))
        return name, self.receivers[name]

    def take_dark(self, note="", keep_raw=False, wait_s=90.0, poll_s=1.0):
        """Take dark on the first receiver (the Qt GUI's take_dark + _dark_on_state + _run_dark_helper). Loading is a
        separate, confirmed step (ops.load_dark)."""
        if not self.dark_runner or not self.dark_options:
            return {"ok": False, "error": "no dark host configured (site file 'dark' section) - Take dark unavailable"}
        name, call = self._primary()
        state = self._call(name, {"command": "get_state"})
        problem = take_dark_problem(state)
        if problem:
            return {"ok": False, "error": problem}
        o = self.dark_options

        def body(op):
            stamp = time.strftime("%Y%m%d_%H%M%S")
            container_dir = o["container_dir"].rstrip("/")
            bp = state.get("bad_pixel_filter") or {}
            stage = "raw_filtered" if bp.get("enabled") else "raw"  # build from the same samples the live data go through
            burst = state["burst_writer"]
            proc = state.get("processor_state") or {}
            tiles = (state.get("effective_config", {}).get("stem_rx") or {}).get("expected_tile_ids")
            context = {"tile_ids": tiles if isinstance(tiles, list) else None, "master_only": None,
                       "subtract_dark_frame": bool(proc.get("subtract_dark_frame")),
                       "apply_blr_correction": bool(proc.get("apply_blr_correction")),
                       "zlp_gain": zlp_gain.dark_context(state)}
            receivers = int(state.get("effective_config", {}).get("num_receivers", 2))
            baseline = int(burst["stats"]["captures_written"])
            saved = {key: burst[key] for key in BURST_KEYS if key in burst}
            op.add(f"{name}: capturing {stage} bursts ({stamp}), {receivers} expected")
            reply = call({"command": "set_runtime", "burst_writer": {
                "action": "arm", "processing_stage": stage,
                "filepath_template": f"{container_dir}/raw/dark_{stamp}_rx{{receiver}}_{{capture}}_{{stage}}.h5",
                "buckets_per_capture": 1, "capture_count": 1, "rearm_after_write": False, "strict_complete": False}})
            if not reply.get("ok"):
                raise RuntimeError(f"{name} refused the dark burst: {reply.get('error')}")
            captured = False
            try:
                for _ in range(max(1, int(wait_s / poll_s))):
                    if op.abort:
                        op.add("aborted while capturing")
                        return
                    self.sleep(poll_s)
                    now = self._call(name, {"command": "get_state"})
                    b = now.get("burst_writer") or {}
                    written = int((b.get("stats") or {}).get("captures_written", baseline)) - baseline
                    if written >= receivers and not b.get("armed") and not b.get("busy"):
                        captured = True
                        break
                if not captured:
                    raise RuntimeError(f"only {written}/{receivers} bursts written in {wait_s:.0f} s")
            finally:
                if not captured:  # settings are accepted only while the burst writer is idle
                    self._call(name, {"command": "set_runtime", "burst_writer": {"action": "abort"}})
                restored = self._call(name, {"command": "set_runtime", "burst_writer": dict(saved)})
                op.add("burst settings restored" if restored.get("ok") else f"burst settings NOT restored: {restored.get('error')}")
            archive = o["archive_dir"].rstrip("/")
            pattern = f"{archive}/raw/dark_{stamp}_rx*_{stage}.h5"
            context_arg = f" --context {shlex.quote(json.dumps(context))}"
            cmd = (f"cd {o['repo']} && python3 -m scripts.dark.take_dark_from_bursts --bursts {shlex.quote(pattern)}"
                   f" --archive-dir {archive} --container-dir {shlex.quote(o['container_dir'])} --stamp {stamp}"
                   f" --note {shlex.quote(str(note))}" + context_arg + ("" if keep_raw else " --delete-bursts"))
            op.add(f"building dark {stamp} on {o['host']} (up to 5 min)")
            try:
                run = self.dark_runner(cmd, 300)
                if "unrecognized arguments: --context" in (run.stderr or ""):  # older dark builder on the host
                    run = self.dark_runner(cmd.replace(context_arg, ""), 300)
            except Exception as error:
                raise RuntimeError(f"dark host {o['host']} unreachable: {error}")
            lines = (run.stdout or "").strip().splitlines()
            try:
                result = json.loads(lines[-1]) if lines else {"ok": False, "error": (run.stderr or "").strip()[-400:] or "no output"}
            except ValueError:
                result = {"ok": False, "error": lines[-1][-400:]}
            if not result.get("ok"):
                raise RuntimeError(f"dark build failed: {result.get('error')}")
            now = self._call(name, {"command": "get_state"})
            self._dark_meta_cache[result["container_path"]] = (result.get("dark_meta"), time.time())
            op.result = {"name": os.path.basename(result["container_path"]), "container_path": result["container_path"],
                         "stamp": stamp, "summary": dark_summary(result),
                         "mismatch": receiver_ops.dark_mismatches(result.get("dark_meta"), now if now.get("ok") else {})}
            op.add(f"dark {op.result['name']} archived, NOT loaded yet (Load new dark)")
        return self._start("take_dark", body)

    def capture_set(self, spec_text):
        """The Qt GUI's 'Run capture set' on the first receiver. Everything that would refuse is checked BEFORE the
        operation starts (the reply carries the reason); flags switched on stay on, the burst writer is left disarmed."""
        try:
            spec = capture_set.parse_spec(str(spec_text))
        except capture_set.CaptureSetError as error:
            return {"ok": False, "error": str(error)}
        name, call = self._primary()
        state = self._call(name, {"command": "get_state"})
        if not state.get("ok", True):
            return {"ok": False, "error": f"{name} unreachable: {state.get('error')}"}
        if not ((state.get("supervisor") or {}).get("acquisition_running", (state.get("acquisition") or {}).get("running"))):
            return {"ok": False, "error": "the receiver must be running for a capture set (start the acquisition first)"}
        problems = capture_set.check_possible(state, spec)
        burst = state.get("burst_writer") or {}
        if burst.get("armed") or burst.get("busy"):
            problems.append("a burst is armed or being written; wait or disarm it first")
        if problems:
            return {"ok": False, "error": "capture set not possible, nothing was taken: " + "; ".join(problems)}
        template = burst.get("filepath_template") or "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5"

        def body(op):
            op.add(f"{name}: capture set " + ", ".join(f"{stage} x{count}" for stage, count in spec))
            manifest = capture_set.run_capture_set(lambda request: self._call(name, request), spec, template,
                                                   log=op.add, sleep=self.sleep, timeout_per_capture=self.capture_timeout_s)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"capture_set_{stamp}.json"
            data = capture_set.manifest_json(manifest)
            os.makedirs(self.manifest_dir, exist_ok=True)
            local = os.path.join(self.manifest_dir, filename)
            with open(local, "w") as handle:
                handle.write(data)
            numbers = burst_number_summary(manifest)
            warnings = [f"{e['stage']}: {e['warning']}" for e in manifest["entries"] if e.get("warning")]
            remote = remote_burst_folder(self.dark_options, template)
            uploaded = ""
            if remote is None or not self.dark_runner:
                uploaded = "not copied to the receiver host (no dark host / burst folder outside the dark mount)"
            else:
                host, folder = remote
                # gzip + base64 on the command line: no stdin through the runner, and well below the Windows command-line limit
                encoded = base64.b64encode(gzip.compress(data.encode())).decode()
                target = f"{folder}/{filename}"
                cmd = (f"mkdir -p {shell_path(folder)} && echo {encoded} | base64 -d | gunzip > {shell_path(target + '.part')}"
                       f" && mv {shell_path(target + '.part')} {shell_path(target)} && echo copied")
                try:
                    run = self.dark_runner(cmd, 120)
                    if "copied" not in (run.stdout or ""):
                        raise RuntimeError((run.stderr or "").strip()[-200:] or "no confirmation")
                    uploaded = f"also on {host}:{target}"
                except Exception as error:
                    uploaded = f"copy to {host} FAILED ({error}); the local copy is saved"
            op.result = {"manifest": filename, "local_path": local, "numbers": numbers, "uploaded": uploaded,
                         "warnings": warnings}
            op.add(f"capture set done ({numbers}); manifest {filename}; {uploaded}")
        return self._start("capture_set", body)

    def load_dark(self, name):
        """Load an archived dark on every receiver: copy it to each receiver host (dark_tools), then at runtime when the
        receiver has float mode, else stage + restart, one receiver at a time (the Qt GUI's _send_dark_load)."""
        name = str(name).strip()
        if not DARK_NAME.fullmatch(name):
            return {"ok": False, "error": "dark name must look like dark_<stamp>.h5"}
        path = f"{self.container_dark_dir}/{name}"
        processor = {"subtract_dark_frame": True, "dark_frame_path": path, "dark_frame_dataset": "/processed"}

        def body(op):
            if self.dark_tools:
                for host in self.receivers:
                    op.add(f"{host}: copying {name}")
                    self.dark_tools[1](name, host)
            for host, call in self.receivers.items():
                if op.abort:
                    op.add("aborted before " + host)
                    return
                state = self._call(host, {"command": "get_state"})
                if (state.get("processor_state") or {}).get("runtime_switchable"):
                    reply = self._call(host, {"command": "set_runtime", "processor": dict(processor)})
                    if not reply.get("ok"):
                        raise RuntimeError(f"{host} refused the dark: {reply.get('error')}")
                    op.add(f"{host}: loaded {path} (no restart); dark subtraction ON")
                else:
                    op.add(f"{host}: staging {path} and restarting the receiver (about 1 min)")
                    receiver_ops.stage_and_restart(call, {"processor": dict(processor)},
                                                   log=lambda t, n=host: op.add(f"{n}: {t}"), sleep=self.sleep)
                    op.add(f"{host}: running with {path}")
        return self._start("load_dark", body)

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
            if command == "ops.take_dark":
                return self.take_dark(request.get("note", ""), bool(request.get("keep_raw", False)))
            if command == "ops.load_dark":
                return self.load_dark(request.get("name", ""))
            if command == "ops.capture_set":
                return self.capture_set(request.get("spec", ""))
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


def site_dark_runner(site):
    """(dark options, runner(command, timeout)) for Take dark: commands run on the site's dark host (ssh, or locally)."""
    import site_ops
    try:
        options = site.dark_options()
        host_key = site.dark["host"]
    except Exception:  # site without a dark section
        return None, None
    return options, (lambda command, timeout: site_ops.run_on(site, host_key, command, timeout=timeout))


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
    dark_options, dark_runner = site_dark_runner(site)
    serve(OpsService(receivers, site_read_regs(site), allow_write=args.allow_write, site_path=args.site,
                     dark_tools=site_dark_tools(site), dark_options=dark_options, dark_runner=dark_runner), args.listen)


if __name__ == "__main__":
    main()
