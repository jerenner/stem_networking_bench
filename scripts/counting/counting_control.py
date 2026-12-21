#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Start, stop and set up electron counting in a running stem_daqiri_rx (needs control.enabled and
counting.enabled in its configuration).

    python counting_control.py status
    python counting_control.py start low=22 high=400
    python counting_control.py start format=stempy scan_shape=[512,512]
    python counting_control.py start select=pristine centroid=true patch=5
    python counting_control.py stop

Settings are the run-time keys of the `counting` block: method, low, high, zlp_low, zlp_high,
excluded_edge_rows, select, cluster_low, pristine_max_size, pristine_max_length, centroid, cluster,
patch, format, filepath_template, max_frames, scan_shape, frames_per_position. They can
change only while nothing is being recorded. Receivers on several hosts: give --endpoint once for each.
"""

import argparse
import json
import sys

import zmq


def request(context, endpoint, message, timeout_ms=5000):
    socket = context.socket(zmq.REQ)
    socket.setsockopt(zmq.LINGER, 0)
    socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
    socket.connect(endpoint)
    try:
        socket.send_string(json.dumps(message))
        return json.loads(socket.recv_string())
    except zmq.Again:
        return {"ok": False, "error": "no answer"}
    finally:
        socket.close()


def parse_setting(text):
    key, separator, value = text.partition("=")
    if not separator:
        raise argparse.ArgumentTypeError(f"{text!r}: expected key=value")
    try:
        return key, json.loads(value)
    except json.JSONDecodeError:
        return key, value


def describe(state):
    stats = state["stats"]
    phase = "recording" if state["recording"] else "writing the rest" if state["busy"] else "idle"
    high = state["high"] or "none"
    extra = [k for k in ("centroid", "cluster") if state[k]] + ([f"{state['patch']}x{state['patch']} patch"] if state["patch"] else [])
    lines = [f"{phase}; {state['method']}, low {state['low']:g}, high {high}, select {state['select']}, format {state['format']}",
             f"  per hit: {' + '.join(['pixel'] + extra)}, {state['bytes_per_event']} bytes; room for {state['max_events_per_frame']} hits per frame",
             f"  {stats['frames']} frames, {stats['events']} events "
             f"({stats['last_events_per_frame']:.0f} per frame in the last bucket), file {state['current_file'] or '-'}"]
    lost = {k: stats[k] for k in ("buckets_dropped", "frames_overflowed", "incomplete_buckets") if stats[k]}
    if lost:
        lines.append("  LOST: " + ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in lost.items()))
    if state["last_error"]:
        lines.append("  ERROR: " + state["last_error"])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("status", "start", "stop", "set"))
    parser.add_argument("settings", nargs="*", type=parse_setting, metavar="key=value")
    parser.add_argument("--endpoint", action="append", help="default tcp://127.0.0.1:5557; repeat for more hosts")
    parser.add_argument("--json", action="store_true", help="print the receiver's counting state as JSON")
    args = parser.parse_args()
    if args.settings and args.action not in ("start", "set"):
        parser.error("settings go with start or set")

    counting = dict(args.settings)
    if args.action in ("start", "stop"):
        counting["action"] = args.action
    message = {"command": "get_state"} if args.action == "status" else {"command": "set_runtime", "counting": counting}
    failed = False
    context = zmq.Context.instance()
    for endpoint in args.endpoint or ["tcp://127.0.0.1:5557"]:
        reply = request(context, endpoint, message)
        ok = reply.get("ok", False)
        failed |= not ok
        if args.json:
            print(json.dumps(reply.get("counting", reply)))
        else:
            print(f"{endpoint}: " + (describe(reply["counting"]) if ok else f"FAILED: {reply.get('error') or reply.get('message')}"))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
