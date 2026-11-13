#!/usr/bin/env python3
"""Fake receiver child for the supervisor end-to-end test: argv[1] = config yaml. Config key `fake.fail_on_start: true`
exits 1 right away (like a missing dark file); `fake.crash_after_s` exits 134 after that many seconds."""
import json
import sys
import time

import yaml
import zmq

cfg = yaml.safe_load(open(sys.argv[1]))
fake = cfg.get("fake", {})
if fake.get("fail_on_start"):
    print("fake rx: refusing to start (simulated)", file=sys.stderr)
    sys.exit(1)
control = cfg["control"]
pending = json.loads(json.dumps(cfg))


def merge(target, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


def state(ok=True, message=""):
    return json.dumps({"ok": ok, "schema": "stem.control.v1", "message": message,
                       "acquisition": {"running": True, "restart_pending": pending != cfg, "restart_requested": False},
                       "effective_config": cfg, "pending_config": pending})


sock = zmq.Context().socket(zmq.REP)
sock.bind(control["endpoint"])
started = time.time()
poller = zmq.Poller()
poller.register(sock, zmq.POLLIN)
while True:
    if fake.get("crash_after_s") is not None and time.time() - started > fake["crash_after_s"]:
        sys.exit(134)
    if not poller.poll(100):
        continue
    request = yaml.safe_load(sock.recv().decode())
    command = request.get("command", "get_state")
    if command == "stage_restart":
        merge(pending, request["updates"])
        sock.send_string(state())
    elif command == "set_runtime":
        update = {k: v for k, v in request.items() if k != "command"}
        merge(cfg, update)
        merge(pending, update)
        sock.send_string(state())
    elif command == "restart":
        path = control["runtime_config_path"]
        with open(path, "w") as handle:
            yaml.safe_dump(pending, handle)
        sock.send_string(state(message="restart accepted"))
        time.sleep(0.2)
        sys.exit(75)
    elif command == "shutdown":
        sock.send_string(state(message="shutdown accepted"))
        time.sleep(0.2)
        sys.exit(0)
    else:
        sock.send_string(state())
