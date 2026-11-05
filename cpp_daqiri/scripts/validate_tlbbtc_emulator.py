#!/usr/bin/env python3
"""Exercise simulated TLBBTC status and mask writes through the supervisor."""

import argparse

from validate_emulated_instrument import read, request


def validate(endpoint, exercise_failures=False):
    instrument = request(endpoint, "get_state").get("instrument", {})
    if (instrument.get("mode") != "emulated_readonly" or not instrument.get("simulated")
            or not instrument.get("capabilities", {}).get("simulated_mask_write")):
        raise RuntimeError("refusing to run without the enabled TLBBTC loopback emulator")

    def call(command, expected="completed", **fields):
        state = read(endpoint, command, 10, **fields)
        if state["operation"]["state"] != expected:
            raise RuntimeError("{} expected {}: {}".format(command, expected, state["operation"]))
        return state["slow_control"]["boards"][fields["board_id"]]

    def fault(board_id, scenario, input_index=6):
        request(endpoint, "emulator.set_slow_control_fault", board_id=board_id,
                scenario=scenario, input_index=input_index)

    original_masks = {}
    try:
        for board_id in (0, 1):
            fault(board_id, "healthy")
            board = call("detector.read_slow_control", board_id=board_id)
            original_masks[board_id] = board["data"]["disable_mask"]
            if len(board["data"]["inputs"]) != 8 or not board["read"]["simulated"]:
                raise RuntimeError("expected eight simulated input bits per board")
        for board_id in (0, 1):
            board = call("detector.set_input_mask", board_id=board_id, disable_mask=0xC0)
            if not board["mask_verified"] or board["data"]["disable_mask"] != 0xC0:
                raise RuntimeError("mask write not verified")
            if any(board["data"]["inputs"][index]["enabled"] for index in (6, 7)):
                raise RuntimeError("mask polarity is incorrect")
            call("detector.set_input_mask", board_id=board_id, disable_mask=original_masks[board_id])
            print("PASS board {}: eight inputs, mask 0xC0, verified readback and restore".format(board_id), flush=True)
        if exercise_failures:
            call("detector.set_input_mask", board_id=0, disable_mask=0)
            fault(0, "stalled")
            data = call("detector.read_slow_control", board_id=0)["data"]
            if not data["stalled"] or data["blocking_mask"] != 0x40:
                raise RuntimeError("stalled input was not identified")
            data = call("detector.set_input_mask", board_id=0, disable_mask=0x40)["data"]
            if data["stalled"] or data["inputs"][6]["synchronized"]:
                raise RuntimeError("mask should bypass the stalled input, not repair its link")
            print("PASS masking a stalled input resumes readout without repairing JESD sync", flush=True)
            fault(0, "healthy")
            call("detector.set_input_mask", board_id=0, disable_mask=0)
            for scenario in ("timeout", "malformed_reply", "missing_firmware"):
                fault(0, scenario)
                board = call("detector.read_slow_control", expected="failed", board_id=0)
                if not board["read"]["stale"]:
                    raise RuntimeError("failed read was not marked stale")
                print("PASS {}: explicit failed/stale readback".format(scenario), flush=True)
            fault(0, "readback_mismatch")
            board = call("detector.set_input_mask", expected="failed", board_id=0, disable_mask=0x80)
            if board["mask_verified"] or board["data"]["disable_mask"] == 0x80:
                raise RuntimeError("failed mask readback incorrectly reported success")
            print("PASS mask readback mismatch: failure is visible", flush=True)
    finally:
        for board_id, mask in original_masks.items():
            fault(board_id, "healthy")
            call("detector.set_input_mask", board_id=board_id, disable_mask=mask)
    print("TLBBTC emulator validation OK (original masks restored): " + endpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:5557")
    parser.add_argument("--exercise-failures", action="store_true")
    args = parser.parse_args()
    validate(args.endpoint, args.exercise_failures)


if __name__ == "__main__":
    main()
