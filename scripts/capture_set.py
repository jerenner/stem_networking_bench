#!/usr/bin/env python3
"""Capture set: take N bursts of each listed processing stage, switching what each stage needs, and write a manifest with the burst
numbers per stage (replaces the manual rx_burst_inventory step). Stdlib only; talks to the receiver through call(request) -> reply dict.

    spec "raw_filtered:3,dark_subtracted:3,dark_blr:3,corrected:3"

Per stage: dark subtraction / BLR are switched on if the stage needs them, the bad-pixel filter is switched on for raw_filtered, the burst writer
is armed with capture_count=N and the set waits until all files are written. Needs a receiver in float mode (state.processor_state.
runtime_switchable) when a stage needs a flag or a different file type; otherwise it refuses before taking anything.
Burst numbers come from the receiver's monotonic counter (burst_writer.next_capture_number): one number per capture, shared by the receivers.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

STAGES = ("raw", "raw_filtered", "dark_subtracted", "dark_blr", "corrected", "thresholded")
NEEDS = {"dark_subtracted": {"subtract_dark_frame"}, "dark_blr": {"subtract_dark_frame", "apply_blr_correction"}}


class CaptureSetError(RuntimeError):
    pass


def parse_spec(text: str) -> list[tuple[str, int]]:
    """'raw_filtered:3, dark_blr:2' (commas or newlines) -> [('raw_filtered', 3), ('dark_blr', 2)]."""
    out: list[tuple[str, int]] = []
    for part in text.replace("\n", ",").split(","):
        part = part.strip()
        if not part:
            continue
        stage, _, count = part.partition(":")
        stage, count = stage.strip(), (count.strip() or "1")
        if stage not in STAGES:
            raise CaptureSetError(f"unknown stage '{stage}' (known: {', '.join(STAGES)})")
        if not count.isdigit() or not 1 <= int(count) <= 1000:
            raise CaptureSetError(f"bad count '{count}' for {stage} (1..1000)")
        out.append((stage, int(count)))
    if not out:
        raise CaptureSetError("empty capture set")
    return out


def _state(call) -> dict:
    reply = call({"command": "get_state"})
    if not reply.get("ok", True):
        raise CaptureSetError(f"receiver state unavailable: {reply.get('error')}")
    return reply


def _set(call, **request) -> dict:
    reply = call({"command": "set_runtime", **request})
    if not reply.get("ok", True):
        raise CaptureSetError(f"receiver refused {list(request)}: {reply.get('error')}")
    return reply


def check_possible(state: dict, spec: list[tuple[str, int]]) -> list[str]:
    """Reasons the set cannot run on this receiver (empty = fine). Checked before anything is taken."""
    problems: list[str] = []
    switchable = bool((state.get("processor_state") or {}).get("runtime_switchable"))
    burst = state.get("burst_writer") or {}
    if not burst.get("capability_enabled", True):
        problems.append("the burst writer is not allocated (enable it in the Apply on restart tab and restart)")
    bp = state.get("bad_pixel_filter") or {}
    proc = state.get("processor_state") or {}
    for stage, _ in spec:
        if stage == "raw_filtered" and not bp.get("available"):
            problems.append("raw_filtered needs the bad-pixel filter mask (not available in this receiver)")
        missing = [k for k in NEEDS.get(stage, ()) if not proc.get(k)]
        if missing and not switchable:
            problems.append(f"{stage} needs {', '.join(missing)} on, which cannot change without a restart (no float mode)")
    int_stages = {"raw", "raw_filtered"}
    is_float_now = bool(burst.get("output_float32"))
    wants_float = any(s not in int_stages for s, _ in spec)
    wants_int = any(s in int_stages for s, _ in spec)
    if not switchable and ((is_float_now and wants_int) or (not is_float_now and wants_float)):
        problems.append("this receiver cannot switch between integer and float burst files without a restart (no float mode)")
    return problems


def run_capture_set(call: Callable[[dict], dict], spec: list[tuple[str, int]], filepath_template: str,
                    log: Callable[[str], None] = lambda text: None, timeout_per_capture: float = 120.0, poll: float = 0.5,
                    sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.time,
                    receivers: int | None = None) -> dict:
    """Run the set; returns the manifest dict. Raises CaptureSetError (nothing is rolled back; captures already taken stay)."""
    state = _state(call)
    problems = check_possible(state, spec)
    if problems:
        raise CaptureSetError("capture set not possible: " + "; ".join(problems))
    receivers = receivers or int((state.get("effective_config") or {}).get("num_receivers", 1))
    burst = state["burst_writer"]
    if burst.get("armed") or burst.get("busy"):
        raise CaptureSetError("a burst is armed or being written; wait or disarm it first")
    original = {"stage": burst.get("processing_stage"), "capture_count": burst.get("capture_count"),
                "rearm_after_write": burst.get("rearm_after_write"), "filepath_template": burst.get("filepath_template"),
                "buckets_per_capture": burst.get("buckets_per_capture")}
    entries: list[dict] = []
    manifest: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "spec": [list(item) for item in spec],
        "filepath_template": filepath_template, "receivers": receivers, "entries": entries,
        "receiver_before": _summary(state),
    }
    for stage, count in spec:
        state = _state(call)
        proc = state.get("processor_state") or {}
        wanted = {key: True for key in NEEDS.get(stage, ())}
        if any(not proc.get(key) for key in wanted):
            log(f"{stage}: switching on {', '.join(wanted)}")
            _set(call, processor=wanted)
        if stage == "raw_filtered" and not (state.get("bad_pixel_filter") or {}).get("enabled"):
            log("raw_filtered: switching the bad-pixel filter on")
            _set(call, bad_pixel_filter={"enabled": True})
        burst = _state(call)["burst_writer"]
        before_number = int(burst.get("next_capture_number", 0))
        written_before = int(burst["stats"]["captures_written"])
        started = clock()
        log(f"{stage}: arming {count} capture(s)")
        _set(call, burst_writer={"action": "arm", "processing_stage": stage, "filepath_template": filepath_template,
                                 "buckets_per_capture": 1, "capture_count": count, "rearm_after_write": count > 1,
                                 "strict_complete": True})
        target = count * receivers
        deadline = clock() + timeout_per_capture * count
        while True:
            burst = _state(call)["burst_writer"]
            written = int(burst["stats"]["captures_written"]) - written_before
            if written >= target and not burst.get("armed") and not burst.get("busy"):
                break
            if clock() > deadline:
                try:
                    _set(call, burst_writer={"action": "abort"})
                finally:
                    pass
                raise CaptureSetError(f"{stage}: only {written}/{target} burst files written before the timeout (aborted)")
            sleep(poll)
        after_number = int(burst.get("next_capture_number", before_number))
        numbers = list(range(before_number, after_number))
        # the thresholded stage keeps values above these (ZLP columns 0-767 / core); the set does not change them
        entry = {"stage": stage, "count": count, "burst_numbers": numbers, "files_written": written,
                 "burst_threshold": dict(burst.get("threshold") or {}),
                 "started_s": started, "finished_s": clock(),
                 "files": [filepath_template.replace("{capture}", str(n)).replace("{stage}", stage).replace("{receiver}", str(r))
                           for n in numbers for r in range(receivers)],
                 "processor": dict((_state(call).get("processor_state") or {})),
                 "bad_pixel_filter": dict((_state(call).get("bad_pixel_filter") or {}))}
        if len(numbers) != count:
            entry["warning"] = f"expected {count} burst numbers, the counter advanced by {len(numbers)}"
        entries.append(entry)
        log(f"{stage}: burst numbers {numbers[0] if numbers else '?'}..{numbers[-1] if numbers else '?'}")
    # leave the burst writer idle with its previous stage
    try:
        _set(call, burst_writer={"action": "disarm", "processing_stage": original["stage"]})
    except CaptureSetError as error:
        log(f"could not restore the burst stage ({error})")
    manifest["receiver_after"] = _summary(_state(call))
    manifest["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return manifest


def _summary(state: dict) -> dict:
    proc = state.get("processor_state") or {}
    root = state.get("effective_config") or {}
    return {
        "processor_state": proc,
        "bad_pixel_filter": {k: (state.get("bad_pixel_filter") or {}).get(k) for k in ("available", "enabled", "threshold", "radius")},
        "sensor_remap": state.get("sensor_remap"),
        "tile_ids": (root.get("stem_rx") or {}).get("expected_tile_ids"),
        "dark": {"path": proc.get("dark_path"), "loaded_unix": proc.get("dark_loaded_unix")},
        "burst_stage": (state.get("burst_writer") or {}).get("processing_stage"),
    }


def manifest_json(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True)
