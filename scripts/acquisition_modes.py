#!/usr/bin/env python3
"""Named acquisition modes: one table of the settings each mode needs, a plan (what must change, in which order, restart or not) computed
against the receiver state, and a one-line badge of the current state. Stdlib only; the GUI only calls these functions.

A mode sets: bad-pixel filter on/off (only if the receiver has the mask), dark subtraction, BLR, the burst stage and the live-view stage, and
whether the burst writer stays armed. The sensor map is NOT part of a mode (separate selection, start-up only).

With float mode in the receiver (state.processor_state.runtime_switchable: processor.always_float + burst_writer.any_stage) every change is a
runtime set_runtime request and no restart is needed; otherwise the plan lists a restart payload (processor flags + stages) instead.
"""

from __future__ import annotations

from typing import Any

MODES: dict[str, dict[str, Any]] = {
    "raw_bursts": {
        "label": "Raw bursts (filtered)",
        "description": "Integer raw_filtered bursts and live view; no dark/BLR processing. For data that is analysed offline.",
        "filter": True, "dark": False, "blr": False, "burst_stage": "raw_filtered", "thin_stage": "raw_filtered",
    },
    "processed_bursts": {
        "label": "Processed bursts (dark + BLR)",
        "description": "Float dark_blr bursts and live view with dark subtraction and BLR on.",
        "filter": True, "dark": True, "blr": True, "burst_stage": "dark_blr", "thin_stage": "dark_blr",
    },
    "live_only": {
        "label": "Live view only",
        "description": "Live view at dark_blr, burst writer disarmed.",
        "filter": True, "dark": True, "blr": True, "burst_stage": None, "thin_stage": "dark_blr", "disarm": True,
    },
    "dark_acquisition": {
        "label": "Dark acquisition",
        "description": "raw_filtered bursts and live view, dark subtraction and BLR off: the state in which a dark is taken.",
        "filter": True, "dark": False, "blr": False, "burst_stage": "raw_filtered", "thin_stage": "raw_filtered",
    },
}

STAGE_NEEDS = {  # processor flags each stage needs (mirrors validate_processing_stage in the receiver)
    "dark_subtracted": {"dark"},
    "dark_blr": {"dark", "blr"},
}


def runtime_switchable(state: dict) -> bool:
    return bool((state.get("processor_state") or {}).get("runtime_switchable"))


def current_settings(state: dict) -> dict:
    """What the receiver is running now, in the vocabulary of a mode."""
    proc = state.get("processor_state") or {}
    eff = (state.get("effective_config") or {}).get("processor", {}) or {}
    bp = state.get("bad_pixel_filter") or {}
    return {
        "filter": bool(bp.get("enabled")),
        "filter_available": bool(bp.get("available")),
        "dark": bool(proc.get("subtract_dark_frame", eff.get("subtract_dark_frame", False))),
        "blr": bool(proc.get("apply_blr_correction", eff.get("apply_blr_correction", False))),
        "burst_stage": (state.get("burst_writer") or {}).get("processing_stage"),
        "burst_armed": bool((state.get("burst_writer") or {}).get("armed")),
        "thin_stage": (state.get("thinned_stream") or {}).get("processing_stage"),
    }


def _target(mode: dict, now: dict) -> dict:
    """The mode's settings adapted to what the receiver offers (filter mask available?)."""
    filter_on = bool(mode["filter"]) and now["filter_available"]
    def stage(name):
        if name == "raw_filtered" and not filter_on:
            return "raw"  # no mask: unfiltered raw is the closest thing
        return name
    return {"filter": filter_on, "dark": mode["dark"], "blr": mode["blr"],
            "burst_stage": stage(mode["burst_stage"]) if mode["burst_stage"] else now["burst_stage"],
            "thin_stage": stage(mode["thin_stage"]), "disarm": bool(mode.get("disarm"))}


def plan(state: dict, mode_name: str) -> dict:
    """{'changes': [text], 'requests': [set_runtime payloads in order], 'restart_updates': {...} or None, 'problems': [text], 'noop': bool}."""
    mode = MODES[mode_name]
    now = current_settings(state)
    want = _target(mode, now)
    changes: list[str] = []
    problems: list[str] = []
    if mode["filter"] and not now["filter_available"]:
        problems.append("the bad-pixel filter mask is not available: raw bursts will be unfiltered 'raw'")
    if want["filter"] != now["filter"]:
        changes.append(f"bad-pixel filter: {'on' if now['filter'] else 'off'} -> {'on' if want['filter'] else 'off'}")
    for key, label in (("dark", "dark subtraction"), ("blr", "BLR correction")):
        if want[key] != now[key]:
            changes.append(f"{label}: {'on' if now[key] else 'off'} -> {'on' if want[key] else 'off'}")
    if want["burst_stage"] != now["burst_stage"]:
        changes.append(f"burst stage: {now['burst_stage']} -> {want['burst_stage']}")
    if want["thin_stage"] != now["thin_stage"]:
        changes.append(f"live-view stage: {now['thin_stage']} -> {want['thin_stage']}")
    if want["disarm"] and now["burst_armed"]:
        changes.append("burst writer: armed -> disarmed")
    result: dict[str, Any] = {"changes": changes, "requests": [], "restart_updates": None, "problems": problems, "noop": not changes}
    if not changes:
        return result

    stage_update: dict[str, Any] = {}
    if want["burst_stage"] != now["burst_stage"]:
        stage_update["burst_writer"] = {"processing_stage": want["burst_stage"]}
    if want["thin_stage"] != now["thin_stage"]:
        stage_update["thinned_stream"] = {"processing_stage": want["thin_stage"]}
    flags = {"subtract_dark_frame": want["dark"], "apply_blr_correction": want["blr"]}
    flags_change = want["dark"] != now["dark"] or want["blr"] != now["blr"]

    if runtime_switchable(state):
        reqs: list[dict] = []
        if want["filter"] != now["filter"]:
            reqs.append({"command": "set_runtime", "bad_pixel_filter": {"enabled": want["filter"]}})
        needs_off = (now["dark"] and not want["dark"]) or (now["blr"] and not want["blr"])
        # Turning a flag ON first, then the stages that need it; turning a flag OFF after the stages that no longer need it.
        if flags_change and not needs_off:
            reqs.append({"command": "set_runtime", "processor": flags})
        disarmed = False
        if now["burst_armed"] and (want["disarm"] or "burst_writer" in stage_update or flags_change):
            # the receiver changes the burst stage, and the dark/BLR flags, only while the burst writer is idle
            reqs.append({"command": "set_runtime", "burst_writer": {"action": "disarm"}})
            disarmed = True
        if stage_update:
            reqs.append({"command": "set_runtime", **stage_update})
        if flags_change and needs_off:
            reqs.append({"command": "set_runtime", "processor": flags})
        if disarmed and not want["disarm"]:
            changes.append("burst writer: disarmed to change the stage (arm it again afterwards)")
        result["requests"] = reqs
    else:
        updates: dict[str, Any] = {"processor": flags}
        updates.update(stage_update)
        result["restart_updates"] = updates
        problems.append("this receiver was started without float mode (processor.always_float): the change needs a receiver restart "
                        "(about 1 minute without data; take the dark again afterwards if the sensor map or tiles changed)")
        if want["filter"] != now["filter"]:
            result["requests"].append({"command": "set_runtime", "bad_pixel_filter": {"enabled": want["filter"]}})
    for needed_stage in (want["burst_stage"], want["thin_stage"]):
        missing = STAGE_NEEDS.get(needed_stage, set()) - {k for k, v in (("dark", want["dark"]), ("blr", want["blr"])) if v}
        if missing:
            problems.append(f"stage {needed_stage} needs {' and '.join(sorted(missing))} on")
    return result


def tile_count(state: dict) -> str:
    root = (state.get("effective_config") or {})
    ids = (root.get("stem_rx") or {}).get("expected_tile_ids")
    if ids is None:
        ids = (root.get("receiver0") or {}).get("expected_tile_ids")
    return f"{len(ids)} tiles" if isinstance(ids, list) else "tiles ?"


def matching_mode(state: dict) -> str | None:
    """Name of the mode whose settings the receiver currently has, else None (custom)."""
    now = current_settings(state)
    for name, mode in MODES.items():
        want = _target(mode, now)
        if (want["filter"] == now["filter"] and want["dark"] == now["dark"] and want["blr"] == now["blr"]
                and want["burst_stage"] == now["burst_stage"] and want["thin_stage"] == now["thin_stage"]
                and (not want["disarm"] or not now["burst_armed"])):
            return name
    return None


def badge(state: dict) -> str:
    """One-line status of everything a mode changes (and the start-up settings it cannot)."""
    now = current_settings(state)
    proc = state.get("processor_state") or {}
    burst = state.get("burst_writer") or {}
    remap = (state.get("sensor_remap") or {})
    dark = proc.get("dark_path") or ((state.get("effective_config") or {}).get("processor", {}) or {}).get("dark_frame_path") or "none"
    dark = str(dark).rsplit("/", 1)[-1]
    filt = "filter ON" if now["filter"] else ("filter off" if now["filter_available"] else "no filter mask")
    dtype = "float32" if burst.get("output_float32") else "int16"
    return (f"bursts {now['burst_stage']} ({dtype}{', armed' if now['burst_armed'] else ''}) | live {now['thin_stage']} | "
            f"dark {'ON' if now['dark'] else 'off'} ({dark}) | BLR {'ON' if now['blr'] else 'off'} | {filt} | {tile_count(state)} | "
            f"sensor map {remap.get('name', 'none')} | {'runtime switching' if runtime_switchable(state) else 'restart needed for mode changes'}")
