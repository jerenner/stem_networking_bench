#!/usr/bin/env python3
"""DoEELS instrument service: the read-only service plus camera power and ADC resync operations.

Phase 3 of docs/CAMERA_HEAD_CONTROL_PLAN.md for the DoEELS camera with the two HTG-940 (TLBBTC) boards.
Modes:
  doeels_hardware  camera lines go to the camera head over SSH (same transport as hardware_readonly)
  doeels_dryrun    every camera line is logged and answered "(dry run)"; reads and board checks are real

Operations run one at a time on the service worker (shared with the reads), report each step in
`operation`, can be aborted between steps (`operation.abort`), and are written to the audit log.
The sequences themselves are in doeels_camera_head.py. Nothing here touches the DAQIRI data path.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path

import doeels_camera_head as head
from stem_instrument_readonly import READS, HardwareReader, ReadOnlyInstrumentService, finite_number

MODES = ("doeels_hardware", "doeels_dryrun")
OPERATIONS = ("camera.power_up", "camera.power_down", "detector.resync", "camera.set_gain")
PARAMETERS = {"camera.set_gain": {"words"}}  # the only operation with a parameter: 6 validated ZLP gain words
BOARD_CTL = Path(__file__).resolve().parents[2] / "scripts" / "fpga" / "board_ctl.py"


def run_camera_line(argv, timeout, line, env=None):
    """(returncode, output) of one fixed line on the camera-head shell; 255 on timeout/transport failure."""
    try:
        with subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            start_new_session=os.name == "posix", env=None if env is None else dict(os.environ, **env),
        ) as process:
            try:
                output, _ = process.communicate(input=line + "\n", timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL) if os.name == "posix" else process.kill()
                except ProcessLookupError:
                    pass
                process.communicate()
                return 255, "timed out after {} s".format(timeout)
            return process.returncode, output[-65536:]
    except OSError as error:
        return 255, str(error)


class BoardChecker:
    """Enabled tiles with rx_valid on each HTG-940 board, read with board_ctl.py.

    Each board entry: name, ip, and either nothing more (the board's 1G cable is on this host: board_ctl runs
    locally) or ssh_host (+ optional ssh_user, identity_file, known_hosts_file) of the host that has the cable.
    """

    KEYS = {"name", "ip", "ssh_host", "ssh_user", "identity_file", "known_hosts_file"}

    def __init__(self, config, runner=None):
        self.boards = config.get("boards", [])
        for board in self.boards:
            if set(board) - self.KEYS or not all(board.get(k) for k in ("name", "ip")):
                raise ValueError("doeels.boards entries need name and ip (optional: " + ", ".join(sorted(self.KEYS - {"name", "ip"})) + ")")
        self.timeout = finite_number(config.get("board_timeout_seconds", 30))
        self.runner = runner or self._board_ctl

    def _board_ctl(self, board, ops):
        with open(BOARD_CTL) as stream:
            script = stream.read()
        if board.get("ssh_host"):
            argv = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=yes"]
            if board.get("identity_file"):
                argv += ["-i", board["identity_file"], "-o", "IdentitiesOnly=yes"]
            if board.get("known_hosts_file"):
                argv += ["-o", "UserKnownHostsFile=" + board["known_hosts_file"]]
            host = board["ssh_host"] if not board.get("ssh_user") else board["ssh_user"] + "@" + board["ssh_host"]
            argv += [host, "python3 - " + board["ip"] + " " + " ".join(ops)]
        else:
            argv = ["python3", "-", board["ip"]] + list(ops)
        done = subprocess.run(argv, input=script, capture_output=True, text=True, timeout=self.timeout)
        lines = done.stdout.strip().splitlines()
        result = json.loads(lines[-1]) if lines else {"ok": False, "error": done.stderr.strip()[-300:]}
        if not result.get("ok"):
            raise RuntimeError(result.get("error") or "no reply")
        return result["results"]

    def check(self):
        boards, synchronized = [], bool(self.boards)
        for board in self.boards:
            try:
                mask, rx_valid = self.runner(board, ["read:0x0420", "read:0x0421"])
                enabled = ~mask & 0x3FFFFFFF
                missing = enabled & ~rx_valid
                entry = {"name": board["name"], "mask": mask, "rx_valid": rx_valid,
                         "missing_tiles": [i for i in range(30) if missing >> i & 1]}
                entry["status"] = "ready" if not missing else "not_locked"
            except Exception as error:  # one board's failure must not hide the other
                entry = {"name": board["name"], "status": "error", "error": str(error)}
            synchronized &= entry["status"] == "ready"
            boards.append(entry)
        return {"synchronized": synchronized if self.boards else None, "boards": boards,
                "links": [b["status"] for b in boards]}


class DoeelsInstrumentService(ReadOnlyInstrumentService):
    def __init__(self, config, reader=None, camera_runner=None, boards=None, clock=time.time, sleep=time.sleep):
        self._ready = threading.Event()  # the parent starts the worker before this constructor finishes
        # The supervisor launches only its known modes, so its YAML says hardware_readonly with service_binary
        # pointing here; the DoEELS mode is doeels.mode (the supervisor forwards camera./detector./operation.*).
        mode = config.get("doeels", {}).get("mode", config.get("mode"))
        if mode not in MODES:
            raise ValueError("unsupported DoEELS instrument mode " + str(mode))
        super().__init__(dict(config, mode="hardware_readonly"), reader=reader, clock=clock)
        self.mode = mode
        options = config.get("doeels", {})
        self.settings = head.Settings(**options.get("settings", {}))
        self.settings.validate()
        self.line_timeout = finite_number(options.get("line_timeout_seconds", 120))
        self.boards = boards if boards is not None else BoardChecker(options)
        self.camera_runner = camera_runner or self._camera_runner_from_config(config)
        self.sleep = sleep
        self.abort = threading.Event()
        with self.lock:
            self.state["mode"] = mode
            self.state["capabilities"].update(
                read_only=False, camera_control=True, detector_control=True,
                commands=self.reader.supported_commands + list(OPERATIONS) + ["operation.abort"],
                dry_run=mode == "doeels_dryrun")
            self.state["camera"]["power_state_source"] = "commanded"
            # last ZLP gain SENT by this service (the camera cannot be read back for it: not verified)
            self.state["camera"]["zlp_gain"] = {
                "words": None, "label": "unknown (not sent since the instrument service started)",
                "source": "", "sent_at": None, "ok": None, "read_back": False,
                "power_up_words": list(self.settings.zlp_gain_words),
                "power_up_label": head.zlp_gain_label(self.settings.zlp_gain_words)}
            self.state["detector"]["boards"] = []
            self.state["operation"]["steps"] = []
        self._ready.set()

    def _camera_runner_from_config(self, config):
        if self.mode == "doeels_dryrun":
            return lambda line: (0, "(dry run)\n")
        from stem_camera_ssh import camera_ssh_command

        camera = config.get("readonly", {}).get("camera", {})
        argv, environment = camera_ssh_command(camera, self.line_timeout)
        return lambda line: run_camera_line(argv, self.line_timeout, line, environment)

    # ---- requests -----------------------------------------------------------------------------

    def handle(self, request):
        command = request.get("command", "instrument.get_state")
        if command == "operation.abort":
            with self.lock:
                running = self.state["operation"]["state"] == "running"
            if running:
                self.abort.set()
            return {"ok": True, "message": "abort requested between steps" if running else "nothing running"}
        if command not in OPERATIONS:
            return super().handle(request)
        extra = set(request) - {"command", "request_id"} - PARAMETERS.get(command, set())
        if extra:
            return {"ok": False, "error": "operations accept no hardware parameters (fixed DoEELS settings)"}
        words = None
        if command == "camera.set_gain":
            try:
                words = head.zlp_gain_words(request.get("words"))
            except ValueError as error:
                return {"ok": False, "error": str(error)}
        with self.lock:
            if self.state["operation"]["state"] == "running":
                return {"ok": False, "error": "an instrument operation is already running"}
            identifier = "op-{:05d}".format(self.next_id)
            self.next_id += 1
            self.abort.clear()
            self.state["operation"] = {"id": identifier, "name": command, "state": "running", "step": "queued",
                                       "completed_steps": 0, "total_steps": 0, "error": "", "steps": []}
            self.tasks.put_nowait(("operation", command, words))
        return {"ok": True, "accepted": True, "operation_id": identifier, "instrument": self.snapshot()}

    # ---- worker -------------------------------------------------------------------------------

    def _work(self):
        self._ready.wait()
        while not self.stopping.is_set():
            try:
                task = self.tasks.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if isinstance(task, tuple):
                    self._run_operation(task[1], task[2] if len(task) > 2 else None)
                else:
                    self._run_read(task)
            finally:
                self.tasks.task_done()

    def _run_read(self, command):
        name = READS[command]
        self._audit("read_started", command)
        try:
            values, raw = self.reader.read(name)
            error = values.pop("read_error", "")
            with self.lock:
                self.state["detector" if name == "links" else "camera"].update(values)
                self.state["reads"][name].update(status="error" if error else "ok", sampled_at=self.clock(),
                                                 error=error, raw=raw[:16384])
                self.state["operation"].update(state="failed" if error else "completed", step="finished",
                                               completed_steps=1, error=error)
            self._audit("read_failed" if error else "read_completed", command, error)
            return values
        except Exception as error:
            with self.lock:
                self.state["reads"][name].update(status="error", error=str(error))
                self.state["operation"].update(state="failed", step="failed", error=str(error))
            self._audit("read_failed", command, str(error))
            return None

    def _plan(self, command, words=None):
        if command == "camera.set_gain":
            return head.plan_set_gain(words)
        if command == "camera.power_up":
            return head.plan_power_up(self.settings)
        if command == "camera.power_down":
            return head.plan_power_down()
        return head.plan_adc_resync(self.settings)

    def _run_operation(self, command, words=None):
        steps = self._plan(command, words)
        total = len(steps) + (1 if command == "detector.resync" else 0)
        with self.lock:
            self.state["operation"].update(total_steps=total, step=steps[0].name)
        self._audit("operation_started", command, "{} steps{}".format(total, ", DRY RUN" if self.mode == "doeels_dryrun" else ""))

        started = [0]  # every step sends exactly one line: progress is updated as each one starts

        def run_line(line):
            with self.lock:
                self.state["operation"].update(completed_steps=started[0], step=steps[started[0]].name)
            started[0] += 1
            code, output = self.camera_runner(line)
            self._audit("camera_line", command, json.dumps({"line": line, "exit": code}))
            return code, output

        def publish(result):  # each step appears in operation.steps as soon as it finishes
            with self.lock:
                self.state["operation"]["steps"].append(
                    {"name": result.name, "ok": result.ok, "seconds": round(result.seconds, 2),
                     "detail": result.detail, "reply": result.excerpt()})

        results = head.run_plan(steps, run_line, log=lambda text: None, sleep=self.sleep, stop=self.abort.is_set,
                                on_result=publish)
        complete = len(results) == len(steps)
        failed = [r for r in results if not r.ok]
        error = ""
        if not complete:
            error = "aborted" if self.abort.is_set() and not failed else "stopped at: " + results[-1].name
        elif failed:
            error = "{} step(s) failed: {}".format(len(failed), ", ".join(r.name for r in failed[:5]))
        if command == "detector.resync" and complete and not failed:
            check = self.boards.check()
            with self.lock:
                self.state["detector"].update(synchronized=check["synchronized"], boards=check["boards"],
                                              links=check["links"])
                self.state["operation"]["steps"].append({
                    "name": "HTG-940 rx_valid on enabled tiles", "ok": bool(check["synchronized"]),
                    "seconds": 0, "detail": json.dumps(check["boards"])})
            if not check["synchronized"]:
                error = "ADC resync done but not every enabled tile has rx_valid: " + "; ".join(
                    "{} {}".format(b["name"], b.get("missing_tiles") or b.get("error", b["status"]))
                    for b in check["boards"] if b["status"] != "ready")
        gain_index = next((i for i, step in enumerate(steps) if (step.line or "").startswith("dsh gain ")), None)
        if gain_index is not None and gain_index < len(results):  # the gain line was sent (it may have failed)
            sent = words if command == "camera.set_gain" else self.settings.zlp_gain_words
            ok = results[gain_index].ok
            with self.lock:
                self.state["camera"]["zlp_gain"].update(
                    words=list(sent), label=head.zlp_gain_label(sent) + ("" if ok else " (FAILED to send)"),
                    source="power_up" if command == "camera.power_up" else "set_gain",
                    sent_at=self.clock(), ok=ok)
        with self.lock:
            if command == "camera.power_up" and complete:
                self.state["camera"]["power_state"] = "configured_unsynced" if not failed else "configured_with_errors"
            elif command == "camera.power_down" and complete:
                self.state["camera"].update(power_state="off", insertion_state="retracted")
            self.state["operation"].update(state="failed" if error else "completed", step="finished",
                                           completed_steps=len(self.state["operation"]["steps"]), error=error)
        self._audit("operation_failed" if error else "operation_completed", command, error)


def main():
    import yaml
    import zmq

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))["instrument"]
    if not config.get("enabled") or config.get("doeels", {}).get("mode", config.get("mode")) not in MODES:
        raise ValueError("requires an enabled instrument with doeels.mode " + " or ".join(MODES))
    endpoint = config.get("endpoint", "ipc:///tmp/stem_daqiri_instrument.ipc")
    if not (endpoint.startswith("ipc://") or endpoint.startswith("tcp://127.0.0.1:")):
        raise ValueError("instrument service endpoint must be local IPC or loopback TCP")
    service = DoeelsInstrumentService(config, reader=HardwareReader(config.get("readonly", {})))
    signal.signal(signal.SIGINT, lambda *_: service.stopping.set())
    signal.signal(signal.SIGTERM, lambda *_: service.stopping.set())
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, 100)
    socket.setsockopt(zmq.SNDTIMEO, 1000)
    try:
        socket.bind(endpoint)
        print(service.mode + " instrument service listening on " + endpoint, flush=True)
        while not service.stopping.is_set():
            try:
                request = socket.recv_json()
            except zmq.Again:
                continue
            except ValueError as error:
                socket.send_json({"ok": False, "error": "invalid JSON: " + str(error)})
                continue
            try:
                response = service.handle(request)
            except Exception as error:
                response = {"ok": False, "error": str(error)}
            socket.send_json(response, allow_nan=False)
    finally:
        service.close()
        socket.close()
        context.term()


if __name__ == "__main__":
    main()
