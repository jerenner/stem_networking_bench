#!/usr/bin/env python3
"""Synthetic PUB/REP server for developing the STEM DAQ GUI without hardware."""

from __future__ import annotations

import argparse
import copy
import json
import math
import signal
import time

import numpy as np


def initial_state(pub_endpoint: str, control_endpoint: str) -> dict:
    processor = {
        "noop": True,
        "subtract_dark_frame": True,
        "dark_frame_path": "/calibration/dark.h5",
        "dark_frame_dataset": "/processed",
        "apply_valid_pixel_mask": True,
        "valid_pixel_mask_dataset": "/valid_pixel_mask",
        "apply_blr_correction": True,
        "blr_rows": 30,
        "blr_zlp_width": 768,
        "blr_zlp_group_columns": 4,
        "blr_core_group_columns": 16,
        "apply_dynamic_half_column_mask": True,
        "dynamic_mask_median_window_pixels": 31,
        "dynamic_mask_threshold_ratio": 1.0,
        "dynamic_mask_threshold_offset": 500.0,
        "dynamic_mask_excluded_edge_rows": 32,
        "dynamic_mask_two_sided": True,
    }
    effective = {
        "source": "network",
        "num_receivers": 2,
        "stem_rx": {
            "frames_per_tensor": 128,
            "header_size": 42,
            "payload_size": 7680,
            "expected_source_mask": 13,
            "batch_close_slack_packets": 512,
            "gpu_header_extract": True,
            "hds": False,
            "tile_duplicate_prefix_to_simulate_payload": True,
            "capture_latency": False,
        },
        "processor": processor,
        "writer": {
            "noop": True,
            "filepath": "/data/stem_continuous.h5",
            "dataset_name": "/processed",
            "num_concurrent": 3,
        },
        "burst_writer": {
            "enabled": True,
            "start_armed": False,
            "processing_stage": "corrected",
            "filepath_template": "/data/stem_burst_rx{receiver}_{capture}_{stage}.h5",
            "dataset_name": "/frames",
            "buckets_per_capture": 2,
            "capture_count": 10,
            "rearm_after_write": True,
            "strict_complete": False,
            "threshold": {"zlp": 0.0, "core_loss": 0.0},
        },
        "thinned_stream": {
            "enabled": True,
            "start_publishing": True,
            "processing_stage": "corrected",
            "endpoint": pub_endpoint,
            "topic_prefix": "stem",
            "total_refresh_hz": 2.0,
            "representative_frame_index": 64,
            "include_representative_frame": True,
            "include_bucket_sum": True,
            "include_cumulative": True,
            "queue_depth": 2,
            "threshold": {"zlp": 0.0, "core_loss": 0.0},
        },
        "control": {
            "enabled": True,
            "start_acquisition": True,
            "endpoint": control_endpoint,
        },
    }
    return {
        "ok": True,
        "schema": "stem.control.v1",
        "message": "",
        "acquisition": {
            "running": True,
            "restart_pending": False,
            "restart_requested": False,
        },
        "supervisor": {
            "state": "running",
            "acquisition_running": True,
            "pid": 12345,
            "public_endpoint": control_endpoint,
            "last_exit_code": 0,
            "last_error": "",
        },
        "instrument": {
            "enabled": True,
            "service_online": True,
            "mode": "mock",
            "camera": {
                "power_state": "off",
                "insertion_state": "retracted",
                "temperature_c": 22.0,
                "target_temperature_c": -20.0,
                "temperatures": {},
                "biases": {},
            },
            "detector": {
                "synchronized": False,
                "aligned": False,
                "links": ["unknown"] * 4,
            },
            "scan": {
                "state": "idle",
                "running": False,
                "scan_number": 0,
                "expected_frames": 1,
                "received_frames": 0,
                "pause_count": 200,
                "read_count": 1,
                "positions_x": 1,
                "rows": 1,
                "flyback": 100,
                "flush_memory": True,
            },
            "operation": {
                "id": "",
                "name": "",
                "state": "idle",
                "step": "",
                "completed_steps": 0,
                "total_steps": 0,
                "error": "",
            },
        },
        "burst_writer": {
            "capability_enabled": True,
            "armed": False,
            "busy": False,
            "output_float32": True,
            "capacity_buckets": 2,
            "processing_stage": "corrected",
            "filepath_template": effective["burst_writer"]["filepath_template"],
            "dataset_name": "/frames",
            "buckets_per_capture": 1,
            "capture_count": 10,
            "rearm_after_write": True,
            "strict_complete": False,
            "threshold": {"zlp": 0.0, "core_loss": 0.0},
            "next_capture_number": 1,  # monotonic {capture} counter, one number per capture shared by the receivers
            "stats": {
                "captures_started": 0,
                "captures_written": 0,
                "buckets_captured": 0,
                "buckets_skipped_busy": 0,
                "rejected_incomplete": 0,
                "aborted": 0,
                "errors": 0,
            },
        },
        "thinned_stream": {
            "capability_enabled": True,
            "publishing": True,
            "endpoint": pub_endpoint,
            "queue_depth": 2,
            "processing_stage": "corrected",
            "topic_prefix": "stem",
            "total_refresh_hz": 2.0,
            "representative_frame_index": 64,
            "include_representative_frame": True,
            "include_bucket_sum": True,
            "include_cumulative": True,
            "threshold": {"zlp": 0.0, "core_loss": 0.0},
            "stats": {
                "products_queued": 0,
                "products_published": 0,
                "products_coalesced": 0,
                "dropped_no_buffer": 0,
                "send_errors": 0,
            },
        },
        "effective_config": effective,
        "pending_config": copy.deepcopy(effective),
    }


def merge(target: dict, update: dict) -> None:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            merge(target[key], value)
        else:
            target[key] = value


def _bad_pixel(state: dict) -> dict:
    return state.setdefault("bad_pixel_filter", {
        "available": True, "enabled": False, "threshold": 64, "radius": 2, "excluded_edge_rows": 32,
        "candidates": 983040, "replaced": 0, "frames_filtered": 0,
    })


def _processor_state(state: dict) -> dict:
    proc = state["effective_config"].get("processor", {})
    return state.setdefault("processor_state", {
        "always_float": False, "runtime_switchable": False,
        "subtract_dark_frame": bool(proc.get("subtract_dark_frame", False)),
        "apply_blr_correction": bool(proc.get("apply_blr_correction", False)),
        "dark_loaded": False, "dark_path": "", "dark_loaded_unix": 0,
    })


def _stage_needs(stage: str, dark: bool, blr: bool) -> str | None:
    """Same rule as validate_processing_stage() in the receiver: what a stage needs that is missing, or None."""
    if stage == "dark_subtracted" and not dark:
        return "dark_subtracted requires processor.subtract_dark_frame=true"
    if stage == "dark_blr" and not (dark and blr):
        return "dark_blr requires dark subtraction and BLR correction"
    return None


CAMERA_OPERATIONS = ["camera.power_up", "camera.power_down", "detector.resync", "camera.set_gain", "operation.abort"]


def enable_camera_control(state: dict) -> None:
    """--camera-control: capabilities and zlp_gain state as the DoEELS instrument service publishes them."""
    instrument = state["instrument"]
    instrument["capabilities"] = {
        "read_only": False, "camera_control": True, "detector_control": True, "dry_run": False,
        "commands": ["camera.read_temperature", "camera.read_biases", "detector.read_link_status"] + CAMERA_OPERATIONS}
    instrument["camera"]["zlp_gain"] = {
        "words": None, "label": "unknown (not sent since the instrument service started)", "source": "",
        "sent_at": None, "ok": None, "read_back": False, "power_up_words": [0] * 6, "power_up_label": "HIGH (all 0)"}


def _mock_gain_sent(camera: dict, words: list, source: str) -> None:
    label = ("HIGH (all 0)" if words == [0] * 6 else "LOW (all 0xFFFFFFFF)" if words == [0xFFFFFFFF] * 6
             else "custom " + " ".join("0x%08X" % w for w in words))
    camera["zlp_gain"].update(words=list(words), label=label, source=source, sent_at=time.time(), ok=True)


def handle(state: dict, request: dict) -> dict:
    command = request.get("command", "get_state")
    bad_pixel = _bad_pixel(state)
    processor_state = _processor_state(state)
    instrument = state["instrument"]
    camera = instrument["camera"]
    detector = instrument["detector"]
    scan = instrument["scan"]
    operation = instrument["operation"]
    immediate_operations = {
        "camera.power_up": ("camera ready", 5),
        "camera.power_down": ("camera off", 2),
        "camera.insert": ("camera inserted", 2),
        "camera.retract": ("camera retracted", 2),
        "detector.resync": ("detector synchronized", 6),
        "detector.auto_align": ("detector aligned", 4),
        "scan.start": ("scan started", 3),
        "scan.stop": ("scan stopped", 2),
    }
    if command in {
        "instrument.get_state",
        "operation.get",
        "camera.read_temperature",
        "camera.read_biases",
        "detector.read_link_status",
    }:
        if command == "camera.read_temperature":
            camera["temperatures"] = {
                name: {"value": camera["temperature_c"] + index * .2, "unit": "C", "valid": True}
                for index, name in enumerate(("Q1", "Q2", "Q3", "Q4", "B1", "B2", "HS1", "HS2"))
            }
        elif command == "camera.read_biases":
            camera["biases"] = {
                "AVDD": {"value": 2.5, "unit": "V"},
                "VDDR": {"value": 1.8, "unit": "V"},
                "BIASN": {"value": .4, "unit": "mA"},
                "N3BUF": {"value": 4.02, "unit": "mA"},
            }
        elif command == "detector.read_link_status":
            detector["modules"] = [
                {"module_id": module, "host": "mock", "register420": 63 if detector["synchronized"] else 0,
                 "status": "ready" if detector["synchronized"] else "unsynchronized",
                 "masks": {"jesd_sync": 63 if detector["synchronized"] else 0}}
                for module in range(4)
            ]
        names = {"camera.read_temperature": "temperature", "camera.read_biases": "biases",
                 "detector.read_link_status": "links"}
        if command in names:
            state["instrument"].setdefault("reads", {})[names[command]] = {
                "status": "ok", "sampled_at": time.time(), "stale": False, "error": ""
            }
        return state
    if command == "scan.configure":
        scan.update(request.get("scan", {}))
        scan["expected_frames"] = (
            int(scan["read_count"]) * int(scan["positions_x"]) * int(scan["rows"])
        )
        scan["state"] = "configured"
        return state
    if command == "scan.abort":
        scan.update({"state": "aborted", "running": False})
        operation.update({"state": "cancelled", "step": "aborted"})
        return state
    if command == "camera.set_gain":  # same checks as doeels_instrument_service (6 int words, 0..0xFFFFFFFF)
        words = request.get("words")
        if (set(request) - {"command", "request_id", "words"} or not isinstance(words, list) or len(words) != 6
                or not all(type(w) is int and 0 <= w <= 0xFFFFFFFF for w in words)):
            raise ValueError("ZLP gain needs 6 integer words in 0..0xFFFFFFFF")
        _mock_gain_sent(camera, words, "set_gain")
        operation.update({"id": "mock-{}".format(int(time.monotonic() * 1000)), "name": command,
                          "state": "completed", "step": "gain sent", "completed_steps": 1, "total_steps": 1,
                          "error": "", "steps": [{"name": "ZLP gain", "ok": True, "seconds": 0, "detail": "ok",
                                                  "reply": "(mock)"}]})
        return state
    if command in immediate_operations:
        message, steps = immediate_operations[command]
        operation.update(
            {
                "id": "mock-{}".format(int(time.monotonic() * 1000)),
                "name": command,
                "state": "completed",
                "step": message,
                "completed_steps": steps,
                "total_steps": steps,
                "error": "",
            }
        )
        if command == "camera.power_up":
            camera.update({"power_state": "ready", "temperature_c": -20.0})
            if "zlp_gain" in camera:
                _mock_gain_sent(camera, camera["zlp_gain"]["power_up_words"], "power_up")
        elif command == "camera.power_down":
            camera.update(
                {
                    "power_state": "off",
                    "insertion_state": "retracted",
                    "temperature_c": 22.0,
                }
            )
        elif command == "camera.insert":
            camera["insertion_state"] = "inserted"
        elif command == "camera.retract":
            camera["insertion_state"] = "retracted"
        elif command == "detector.resync":
            detector.update({"synchronized": True, "links": ["ready"] * 4})
        elif command == "detector.auto_align":
            detector["aligned"] = True
        elif command == "scan.start":
            scan.update(
                {
                    "state": "running",
                    "running": True,
                    "scan_number": scan["scan_number"] + 1,
                    "received_frames": 0,
                }
            )
        elif command == "scan.stop":
            scan.update({"state": "stopped", "running": False})
        state["message"] = message
        return state
    if command == "set_runtime":
        # same rules as the receiver (stem_rx_main.cpp apply_runtime): filter first, raw_filtered needs it on,
        # it cannot be switched off while a stage uses raw_filtered
        if "bad_pixel_filter" in request:
            node = request["bad_pixel_filter"]
            enabled = bool(node.get("enabled", bad_pixel["enabled"]))
            threshold = int(node.get("threshold", bad_pixel["threshold"]))
            radius = int(node.get("radius", bad_pixel["radius"]))
            if not enabled and bad_pixel["enabled"] and "raw_filtered" in (
                    state["burst_writer"]["processing_stage"], state["thinned_stream"]["processing_stage"]):
                raise ValueError("cannot disable the bad-pixel filter while a stage uses raw_filtered")
            if not bad_pixel["available"] and enabled:
                raise ValueError("bad-pixel filter unavailable")
            if not 1 <= radius <= 4 or not 0 <= threshold <= 4095:
                raise ValueError("bad_pixel_filter radius must be 1..4, threshold 0..4095")
            bad_pixel.update({"enabled": enabled, "threshold": threshold, "radius": radius})
        if "processor" in request:
            # receiver: runtime dark/BLR needs processor.always_float; a flag cannot go off while a stage needs it
            node = request["processor"]
            if not processor_state["always_float"]:
                raise ValueError("runtime dark/BLR switching needs processor.always_float=true (start-up setting)")
            if state["burst_writer"].get("armed") or state["burst_writer"].get("busy"):
                raise ValueError("dark/BLR settings cannot change while the burst writer is armed or writing: disarm it first")
            dark = bool(node.get("subtract_dark_frame", processor_state["subtract_dark_frame"]))
            blr = bool(node.get("apply_blr_correction", processor_state["apply_blr_correction"]))
            for section, label in (("burst_writer", "burst_writer"), ("thinned_stream", "thinned_stream")):
                problem = _stage_needs(state[section]["processing_stage"], dark, blr)
                if problem:
                    raise ValueError(f"{label}.processing_stage={problem}")
            processor_state.update({"subtract_dark_frame": dark, "apply_blr_correction": blr})
            root = {"subtract_dark_frame": dark, "apply_blr_correction": blr}
            if node.get("dark_frame_path"):
                processor_state.update({"dark_loaded": True, "dark_path": node["dark_frame_path"], "dark_loaded_unix": 1})
                root.update({"dark_frame_path": node["dark_frame_path"],
                             "dark_frame_dataset": node.get("dark_frame_dataset", "/processed")})
            for config in ("effective_config", "pending_config"):
                state[config].setdefault("processor", {}).update(root)
        for section in ("thinned_stream", "burst_writer"):
            if section in request and request[section].get("processing_stage") in ("dark_subtracted", "dark_blr"):
                problem = _stage_needs(request[section]["processing_stage"], processor_state["subtract_dark_frame"],
                                       processor_state["apply_blr_correction"])
                if problem:
                    raise ValueError(f"{section}.processing_stage={problem}")
            if section in request and request[section].get("processing_stage") == "raw_filtered" and not bad_pixel["enabled"]:
                raise ValueError(f"{section}.processing_stage=raw_filtered needs the bad-pixel filter enabled")
        if "thinned_stream" in request:
            update = dict(request["thinned_stream"])
            accumulation = update.pop("accumulation", None)
            if accumulation is not None:
                if accumulation.get("action") != "restart":
                    raise ValueError("accumulation action must be restart")
                state["accumulation_epoch"] = state.get("accumulation_epoch", 1) + 1
            state["thinned_stream"].update(update)
            root = state["effective_config"]["thinned_stream"]
            root.update(update)
            state["pending_config"]["thinned_stream"].update(update)
        if "burst_writer" in request:
            update = dict(request["burst_writer"])
            action = update.pop("action", "")
            base = int(update.pop("capture_index_base", 0) or 0)  # coordinator floor (several hosts), never lowers
            state["burst_writer"].update(update)
            state["effective_config"]["burst_writer"].update(update)
            state["pending_config"]["burst_writer"].update(update)
            if action == "arm":
                state["burst_writer"]["armed"] = True
                state["burst_writer"]["stats"]["captures_started"] += 1
                burst = state["burst_writer"]
                burst["next_capture_number"] = max(int(burst.get("next_capture_number", 1)), base)
            elif action in {"disarm", "abort"}:
                state["burst_writer"]["armed"] = False
        return state
    if command == "stage_restart":
        merge(state["pending_config"], request["updates"])
        state["acquisition"]["restart_pending"] = True
        return state
    if command == "discard_restart":
        state["pending_config"] = copy.deepcopy(state["effective_config"])
        state["acquisition"]["restart_pending"] = False
        return state
    if command == "restart":
        state["effective_config"] = copy.deepcopy(state["pending_config"])
        state["acquisition"]["restart_pending"] = False
        state["message"] = "mock restart complete"
        return state
    if command == "start_acquisition":
        state["acquisition"]["running"] = True
        state["supervisor"]["state"] = "running"
        state["supervisor"]["acquisition_running"] = True
        return state
    if command in {"stop_acquisition", "shutdown"}:
        state["acquisition"]["running"] = False
        state["supervisor"]["state"] = "stopped"
        state["supervisor"]["acquisition_running"] = False
        return state
    if command != "get_state":
        return {"ok": False, "error": f"unknown command {command}"}
    if bad_pixel["enabled"]:
        bad_pixel["frames_filtered"] += 128
        bad_pixel["replaced"] += 20000
    return state


def simulate_burst_write(state: dict, receiver: int, sim: dict) -> bool:
    """--simulate-bursts: count one capture of `receiver` as written while the burst writer is armed (no file is written).
    Each receiver writes capture_count captures per arm (0 = unlimited); when all receivers are done the writer disarms.
    sim holds the per-arm counters between calls. Returns True when a capture was counted."""
    burst = state["burst_writer"]
    if not burst.get("armed"):
        return False
    stats = burst["stats"]
    if sim.get("arm") != stats["captures_started"]:
        sim.clear()
        sim["arm"] = stats["captures_started"]
        sim["per_rx"] = {}
    count = int(burst.get("capture_count", 1))
    done = sim["per_rx"].get(receiver, 0)
    if count and done >= count:
        return False
    if done + 1 > max(sim["per_rx"].values(), default=0):  # the first receiver to reach a new capture takes its number
        burst["next_capture_number"] = int(burst.get("next_capture_number", 1)) + 1
    sim["per_rx"][receiver] = done + 1
    stats["captures_written"] += 1
    stats["buckets_captured"] += int(burst.get("buckets_per_capture", 1))
    receivers = int(state["effective_config"].get("num_receivers", 2))
    if count and len(sim["per_rx"]) >= receivers and all(n >= count for n in sim["per_rx"].values()):
        burst["armed"] = False
    return True


def synthetic_frame(receiver: int, batch: int, height: int, width: int) -> np.ndarray:
    rows = np.arange(height, dtype=np.float32)[:, None]
    columns = np.arange(width, dtype=np.float32)[None, :]
    center = (batch * 17 + receiver * 71) % width
    peak = 1200 * np.exp(-0.5 * ((columns - center) / 16) ** 2)
    band = 80 * np.sin(columns / 47 + batch / 11)
    split = np.where(rows < height / 2, 1.0, 0.72)
    return (peak + band + rows * 0.08) * split


def main() -> None:
    import zmq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pub-endpoint", default="tcp://127.0.0.1:5556")
    parser.add_argument("--control-endpoint", default="tcp://127.0.0.1:5557")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--simulate-bursts", action="store_true",
                        help="count armed burst captures as written (no files) so multi-step jobs like Take dark can proceed")
    parser.add_argument("--camera-control", action="store_true",
                        help="announce the DoEELS camera operations (power up/down, ADC resync, ZLP gain) like the "
                             "doeels instrument service, so the GUIs show their camera controls")
    parser.add_argument("--always-float", action="store_true",
                        help="behave like a receiver started with processor.always_float (runtime dark/BLR/stage switching)")
    args = parser.parse_args()

    context = zmq.Context.instance()
    publisher = context.socket(zmq.PUB)
    publisher.bind(args.pub_endpoint)
    control = context.socket(zmq.REP)
    control.bind(args.control_endpoint)
    poller = zmq.Poller()
    poller.register(control, zmq.POLLIN)
    state = initial_state(args.pub_endpoint, args.control_endpoint)
    if args.camera_control:
        enable_camera_control(state)
    if args.always_float:
        _processor_state(state).update({"always_float": True, "runtime_switchable": True})
    running = True

    def stop(*_args) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    batch = 0
    next_product = time.monotonic() + 0.3
    print(
        f"Mock STEM DAQ: PUB {args.pub_endpoint}, REP {args.control_endpoint}",
        flush=True,
    )
    cumulative_state: dict = {}
    burst_sim: dict = {}
    while running:
        events = dict(poller.poll(20))
        if control in events:
            try:
                reply = handle(state, control.recv_json())
            except Exception as error:
                reply = {"ok": False, "error": str(error)}
            control.send_json(reply)
        if (
            state["acquisition"]["running"]
            and state["thinned_stream"]["publishing"]
            and time.monotonic() >= next_product
        ):
            receiver = batch % 2
            frame = synthetic_frame(receiver, batch, args.height, args.width)
            bucket_sum = frame * (120 + 8 * math.sin(batch / 9))
            epoch = state.get("accumulation_epoch", 1)
            if cumulative_state.get("epoch") != epoch:
                cumulative_state.clear()
                cumulative_state["epoch"] = epoch
            record = cumulative_state.setdefault(
                receiver, {"image": np.zeros_like(bucket_sum, dtype=np.float64), "buckets": 0}
            )
            record["image"] += bucket_sum
            record["buckets"] += 1
            stage = state["thinned_stream"]["processing_stage"]
            topic = f"{state['thinned_stream']['topic_prefix']}/rx/{receiver}/{stage}"
            parts = ["metadata"]
            payloads: list[bytes] = []
            if state["thinned_stream"]["include_representative_frame"]:
                parts.append("representative")
                payloads.append(frame.astype("<f4").tobytes())
            if state["thinned_stream"]["include_bucket_sum"]:
                parts.append("sum")
                payloads.append(bucket_sum.astype("<f4").tobytes())
            if state["thinned_stream"].get("include_cumulative", True):
                parts.append("cumulative")
                payloads.append(record["image"].astype("<f4").tobytes())
            metadata = {
                "schema": "stem.thinned.v1",
                "receiver_id": receiver,
                "interface_name": f"mock_rx_{receiver}",
                "batch_index": batch,
                "first_frame": batch * 128,
                "frames_in_bucket": 128,
                "complete": True,
                "received_packets": 46080,
                "expected_packets": 46080,
                "processing_stage": stage,
                "dtype": "float32",
                "byte_order": "little",
                "height": args.height,
                "width": args.width,
                "representative_frame_index": state["thinned_stream"][
                    "representative_frame_index"
                ],
                "parts": parts,
            }
            if "cumulative" in parts:
                metadata["accumulation"] = {
                    "epoch": epoch,
                    "buckets": record["buckets"],
                    "frames": record["buckets"] * 128,
                    "effective_frames": float(record["buckets"] * 128),
                    "stage": stage,
                    "internal_dtype": "float64",
                }
            publisher.send_multipart(
                [
                    topic.encode(),
                    json.dumps(metadata).encode(),
                    *payloads,
                ]
            )
            if args.simulate_bursts:
                simulate_burst_write(state, receiver, burst_sim)
            state["thinned_stream"]["stats"]["products_queued"] += 1
            state["thinned_stream"]["stats"]["products_published"] += 1
            batch += 1
            rate = max(0.1, float(state["thinned_stream"]["total_refresh_hz"]))
            next_product = time.monotonic() + 1 / rate

    publisher.close()
    control.close()


if __name__ == "__main__":
    main()
