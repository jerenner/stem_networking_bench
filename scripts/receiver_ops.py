#!/usr/bin/env python3
"""Safe, minimal changes of a running receiver through its supervisor control endpoint (5557). Stdlib only.

Why: the GUI's "Apply on restart" tab used to send EVERY field it shows. On 2026-11-02 a tab that had not been filled from the
receiver staged a refresh rate of 0.0 Hz, a median window of 1 and a mistyped dataset name, the receiver rejected the restart
and the supervisor stayed in "restarting". These helpers send only what changed and verify what the receiver actually staged.

control_call(request: dict) -> dict is any function that sends one request to the control endpoint and returns the reply.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import zlp_gain  # same folder (scripts/): the ZLP gain last sent, for the dark comparison


def restart_stage_problems(updates: dict, bad_pixel_available: bool = True,
                           sensor_maps_available: list[str] | None = None) -> list[str]:
    """Settings of a restart that the receiver would REFUSE at start-up (it then exits and the supervisor loops in RESTARTING).

    Mirrors validate_processing_stage() in rx/stem_rx_main.cpp for the burst writer and the thinned (live) stream:
      dark_subtracted  needs processor.subtract_dark_frame
      dark_blr         needs processor.subtract_dark_frame and processor.apply_blr_correction
      corrected / thresholded need a float processor path (any of dark, valid mask, BLR, dynamic mask on, or noop off)
      raw_filtered     needs the bad-pixel filter mask available
      sensor_remap.map must be "none" or a map name listed by the receiver (sensor_maps_available; None = not checked)
    updates = the full restart payload as built by restart_updates() (burst_writer, thinned_stream, processor)."""
    proc = updates.get("processor", {}) or {}
    dark = bool(proc.get("subtract_dark_frame"))
    blr = bool(proc.get("apply_blr_correction"))
    floaty = (not proc.get("noop", True)) or dark or bool(proc.get("apply_valid_pixel_mask")) or blr or \
        bool(proc.get("apply_dynamic_half_column_mask"))
    problems: list[str] = []
    wanted = (updates.get("sensor_remap", {}) or {}).get("map")
    if wanted not in (None, "none") and sensor_maps_available is not None and wanted not in sensor_maps_available:
        problems.append(f"sensor map '{wanted}' is not in the receiver's map file (available: "
                        f"{', '.join(sensor_maps_available) or 'none: no sensor_remap.file configured'})")
    for key, label in (("burst_writer", "burst stage"), ("thinned_stream", "live-view stage")):
        node = updates.get(key, {}) or {}
        if not node.get("enabled", True):
            continue
        stage = node.get("processing_stage")
        if stage == "dark_subtracted" and not dark:
            problems.append(f"{label} 'dark_subtracted' needs 'Subtract dark frame' ticked (Apply on restart tab)")
        elif stage == "dark_blr" and not (dark and blr):
            need = [n for n, ok in (("Subtract dark frame", dark), ("Apply BLR", blr)) if not ok]
            problems.append(f"{label} 'dark_blr' needs {' and '.join(need)} ticked (Apply on restart tab)")
        elif stage in ("corrected", "thresholded") and not floaty:
            problems.append(f"{label} '{stage}' needs a float processing path (tick Subtract dark frame or Apply BLR, or untick 'No-op')")
        elif stage == "raw_filtered" and not bad_pixel_available:
            problems.append(f"{label} 'raw_filtered' needs the bad-pixel filter mask (receiver started without it)")
    return problems


def restart_guard_notice(guard: dict | None, seen_id: int | None) -> tuple[int, str | None]:
    """Supervisor safety net report (state.supervisor.restart_guard) -> (new seen id, text to show or None).

    The first state after the GUI connects only records the id (an old failure is not announced again); a later increase means a
    restart just failed: either the supervisor restored the last working configuration (rolled_back) or there was none to restore."""
    guard = guard or {}
    failure_id = int(guard.get("failure_id", 0) or 0)
    if seen_id is None or failure_id <= seen_id:
        return failure_id, None
    reason = str(guard.get("failure", "")) or "the receiver exited during start-up"
    if guard.get("rolled_back"):
        text = ("The receiver could not start with the settings that were just applied, so the supervisor restored the last "
                "configuration that worked and is restarting with it.\n\nReason: " + reason +
                "\n\nThe Apply on restart tab is reloaded from the restored receiver; your changes were NOT applied. "
                "See rx_log.bat for the receiver's own message.")
    else:
        text = ("The receiver could not start and there is no earlier working configuration to restore.\n\nReason: " + reason +
                "\n\nStop and start acquisition from the supervisor, or restart the receiver container (rx_stop/rx_start).")
    return failure_id, text


def flags_needed_for_stage_error(error: str) -> dict | None:
    """The receiver refused a stage because dark/BLR is off ('...processing_stage=dark_blr requires dark subtraction and BLR correction').
    Returns the runtime processor update that would satisfy it ({"subtract_dark_frame": True, ...}) or None if it is another error."""
    text = (error or "").lower()
    if "processing_stage" not in text or "requires" not in text:
        return None
    if "dark_blr" in text or ("dark" in text and "blr" in text):
        return {"subtract_dark_frame": True, "apply_blr_correction": True}
    if "dark_subtracted" in text or "subtract_dark_frame" in text:
        return {"subtract_dark_frame": True}
    return None


def dark_mismatches(meta: dict | None, state: dict) -> list[str]:
    """Differences between how the loaded dark was taken (dark_meta of the dark builder) and what the receiver is doing now.

    A dark must be taken in the state the data is taken in: same bad-pixel filter state, same sensor map, same tile list. meta None =
    the dark has no metadata (taken before this feature): no comparison possible."""
    if not meta:
        return []
    out: list[str] = []
    bp_now = (state.get("bad_pixel_filter") or {})
    bp_dark = meta.get("bad_pixel_filter") or {}
    if bp_dark and bp_now.get("available"):
        if bool(bp_dark.get("enabled")) != bool(bp_now.get("enabled")):
            out.append(f"the dark was taken with the bad-pixel filter {'ON' if bp_dark.get('enabled') else 'OFF'}, it is "
                       f"{'ON' if bp_now.get('enabled') else 'OFF'} now")
        elif bp_dark.get("enabled") and bp_dark.get("threshold") != bp_now.get("threshold"):
            out.append(f"the dark was taken with filter threshold {bp_dark.get('threshold')}, it is {bp_now.get('threshold')} now")
    map_dark = (meta.get("sensor_remap") or {}).get("name", "none")
    map_now = (state.get("sensor_remap") or {}).get("name", "none")
    if meta.get("sensor_remap") is not None and map_dark != map_now:
        out.append(f"the dark was taken with sensor map '{map_dark}', the receiver uses '{map_now}' now: pixel order differs")
    ctx = meta.get("context") or {}
    gain_dark = (ctx.get("zlp_gain") or {}).get("words")
    gain_now = zlp_gain.sent_words(state)
    if isinstance(gain_dark, list) and gain_now is not None and list(gain_dark) != gain_now:
        out.append(f"the dark was taken with ZLP gain {zlp_gain.label(gain_dark)}, the gain last sent to the camera is "
                   f"{zlp_gain.label(gain_now)}: ZLP baselines differ")
    tiles_dark = ctx.get("tile_ids")
    root = state.get("effective_config") or {}
    tiles_now = (root.get("stem_rx") or {}).get("expected_tile_ids")
    if isinstance(tiles_dark, list) and isinstance(tiles_now, list) and sorted(tiles_dark) != sorted(tiles_now):
        out.append(f"the dark was taken with {len(tiles_dark)} tiles, the receiver expects {len(tiles_now)} now "
                   "(a masked region is not zero in the old dark)")
    return out


def leaf_paths(updates: dict, prefix: tuple = ()) -> dict[tuple, Any]:
    """{('processor', 'dark_frame_path'): '/x.h5', ...}: every non-dict value (lists are leaves)."""
    out: dict[tuple, Any] = {}
    for key, value in updates.items():
        if isinstance(value, dict):
            out.update(leaf_paths(value, prefix + (key,)))
        else:
            out[prefix + (key,)] = value
    return out


def diff_updates(baseline: dict, current: dict) -> list[tuple[tuple, Any, Any]]:
    """Leaves of `current` that differ from (or are missing in) `baseline`: [(path, old, new)], sorted by path."""
    old, new = leaf_paths(baseline), leaf_paths(current)
    return sorted(((path, old.get(path), value) for path, value in new.items() if path not in old or old[path] != value),
                  key=lambda item: item[0])


def nest_changes(changes) -> dict:
    """[(path, old, new)] -> nested dict holding only the new values."""
    out: dict = {}
    for path, _old, value in changes:
        node = out
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return out


def describe_changes(changes, limit: int = 15) -> str:
    lines = [f"{'.'.join(path)}: {old!r} -> {new!r}" for path, old, new in changes[:limit]]
    if len(changes) > limit:
        lines.append(f"... and {len(changes) - limit} more")
    return "\n".join(lines)


def config_diff(effective: dict, pending: dict) -> set[str]:
    """Dotted paths whose value differs between the running (effective) and the staged (pending) configuration."""
    diffs: set[str] = set()
    for path in set(leaf_paths(effective)) | set(leaf_paths(pending)):
        e, p = leaf_paths(effective).get(path), leaf_paths(pending).get(path)
        if e != p:
            diffs.add(".".join(path))
    return diffs


def _matches(effective: dict, updates: dict) -> bool:
    eff = leaf_paths(effective)
    for path, value in leaf_paths(updates).items():
        got = eff.get(path)
        if isinstance(value, float) or isinstance(got, float):
            try:
                if abs(float(got) - float(value)) > 1e-9:
                    return False
            except (TypeError, ValueError):
                return False
        elif got != value:
            return False
    return True


def stage_and_restart(
    control_call: Callable[[dict], dict],
    updates: dict,
    log: Callable[[str], None] = print,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.monotonic,
    timeout: float = 150.0,
) -> dict:
    """stage_restart(updates), check that ONLY those settings differ from the running config, restart, wait until the receiver
    is back with the new values. On any problem the staged changes are discarded and RuntimeError is raised, so a rejected
    restart can never leave the receiver half-staged. Returns the final get_state reply."""
    state = control_call({"command": "get_state"})
    if not state.get("ok"):
        raise RuntimeError(f"receiver control: {state.get('error', 'no state')}")
    if not state.get("acquisition", {}).get("running"):
        raise RuntimeError("acquisition is not running: start it first (a restart is staged inside the running receiver)")
    allowed = {".".join(path) for path in leaf_paths(updates)}
    staged = control_call({"command": "stage_restart", "updates": updates})
    if not staged.get("ok"):
        raise RuntimeError(f"receiver rejected the staged settings: {staged.get('error')}")
    try:
        state = control_call({"command": "get_state"})
        diffs = config_diff(state.get("effective_config", {}), state.get("pending_config", {}))
        unexpected = diffs - allowed
        if unexpected:
            raise RuntimeError("the receiver has other staged changes than the ones requested "
                               f"({', '.join(sorted(unexpected))}); discarded, nothing restarted")
        if not diffs:
            log("nothing differs from the running configuration: no restart needed")
            control_call({"command": "discard_restart"})
            return state
        log("staged: " + ", ".join(sorted(diffs)))
        restarted = control_call({"command": "restart"})
        if not restarted.get("ok"):
            raise RuntimeError(f"receiver rejected the restart: {restarted.get('error')}")
        sleep(8.0)
        deadline = now() + timeout
        while True:
            try:
                state = control_call({"command": "get_state"})
            except Exception:  # the control endpoint is down while the supervisor relaunches the receiver
                state = {}
            acquisition = state.get("acquisition", {})
            if (state.get("ok") and acquisition.get("running") and not acquisition.get("restart_requested")
                    and state.get("supervisor", {}).get("state", "running") == "running"
                    and _matches(state.get("effective_config", {}), updates)):
                break
            if now() > deadline:
                raise RuntimeError(f"receiver did not come back with the new settings within {timeout:.0f} s")
            sleep(3.0)
    except Exception:
        try:
            control_call({"command": "discard_restart"})
        except Exception:
            pass
        raise
    log("receiver restarted with the new settings")
    return state


def apply_dark(
    control_call: Callable[[dict], dict],
    dark_container_path: str,
    expected_tile_ids: list[int] | None = None,
    stage: str = "dark_subtracted",
    log: Callable[[str], None] = print,
    **kwargs,
) -> dict:
    """Subtract the dark at `dark_container_path` (path INSIDE the container, e.g. /data/darks/dark_<stamp>.h5) on one receiver:
    one minimal stage+restart (dark settings, optionally the tile list), then the thinned stream stage (live, no restart)."""
    updates: dict = {"processor": {"subtract_dark_frame": True, "dark_frame_path": dark_container_path,
                                   "dark_frame_dataset": "/processed"}}
    if expected_tile_ids:
        updates["stem_rx"] = {"expected_tile_ids": list(expected_tile_ids)}
    state = stage_and_restart(control_call, updates, log=log, **kwargs)
    reply = control_call({"command": "set_runtime", "thinned_stream": {"processing_stage": stage}})
    if not reply.get("ok"):
        raise RuntimeError(f"set_runtime stage {stage} rejected: {reply.get('error')}")
    log(f"thinned stream stage: {reply.get('thinned_stream', {}).get('processing_stage', stage)}")
    return state
