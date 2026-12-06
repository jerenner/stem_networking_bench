"""Shared pieces for trigger-menu runs: the event schedule, expected spectra and the attribution of fires.

An event (receiver YAML synthetic.spectrum.events, or a plain list in a JSON/YAML file) plays scene
`scene` and multiplies the counts in `window_eV` by `scale` during frames [start_frame, start_frame +
frames), optionally repeated every `every_frames`. With `ramp_frames` the change grows linearly over that
many frames instead of stepping. Each event has two change points: its start and its end.
"""
from __future__ import annotations

import re

import numpy as np


def parse_log(text: str) -> dict:
    """Rate, frames and drops from the receiver's log."""
    out = {}
    m = re.search(r"synthetic complete rx=0 elapsed=([\d.]+) packets=(\d+) frames=(\d+) buckets=(\d+).*?"
                  r"incomplete=(\d+) pool_drops=(\d+).*?max_lag_ms=([\d.]+) final_lag_ms=([\d.]+)", text)
    if m:
        out.update({"elapsed_s": float(m[1]), "packets": int(m[2]), "frames": int(m[3]), "buckets": int(m[4]),
                    "incomplete": int(m[5]), "pool_drops": int(m[6]), "max_lag_ms": float(m[7]),
                    "final_lag_ms": float(m[8])})
    m = re.search(r"synthetic aggregate .*? packet_Gbps=([\d.]+) completed_Gbps=([\d.]+)", text)
    if m:
        out.update({"packet_Gbps": float(m[1]), "completed_Gbps": float(m[2])})
    if "elapsed_s" in out:
        out["frames_per_s"] = out["frames"] / out["elapsed_s"]
    return out


def load_events(events: list[dict], total_frames: int) -> list[dict]:
    out = []
    for e in events or []:
        every = int(e.get("every_frames", 0))
        count = int(e.get("count", 0 if every else 1))
        reps = count if count else (max(0, (total_frames - int(e["start_frame"])) // every + 1) if every else 1)
        for r in range(reps):
            start = int(e["start_frame"]) + r * every
            if start >= total_frames:
                break
            out.append({"label": e.get("label", "") + (f"#{r}" if reps > 1 else ""), "start": start,
                        "end": start + int(e["frames"]), "scene": int(e.get("scene", 0)),
                        "window": e.get("window_eV"), "scale": float(e.get("scale", 1.0)),
                        "ramp": int(e.get("ramp_frames", 0))})
    return sorted(out, key=lambda e: e["start"])


def event_at(events: list[dict], frame: int) -> tuple[dict | None, float]:
    """(the first event active at this frame, how far its change has grown: 0..1)."""
    for e in events:
        if e["start"] <= frame < e["end"]:
            return e, (min(1.0, (frame - e["start"] + 1) / e["ramp"]) if e["ramp"] > 0 else 1.0)
    return None, 0.0


def stitched_from_raw(raw: np.ndarray, lw: int, lanes: int, zw: int) -> np.ndarray:
    s = raw[..., :lw].copy()
    for lane in range(1, lanes):
        s += raw[..., lane * lw:(lane + 1) * lw]
    return np.concatenate([s, raw[..., zw:]], axis=-1)


def expected_spectrum(scenes: np.ndarray, centers: np.ndarray, event: dict | None, grown: float) -> np.ndarray:
    """Expected counts per stitched column for one frame (as rx/stem_synthetic_spectrum.cu makes them)."""
    if event is None:
        return scenes[0]
    s = scenes[0] + grown * (scenes[event["scene"]] - scenes[0])
    if event["window"] is not None:
        lo, hi = event["window"]
        s = np.where((centers >= lo) & (centers < hi), s * (1.0 + grown * (event["scale"] - 1.0)), s)
    return s


def change_points(events: list[dict], total_frames: int) -> list[dict]:
    """Start and end of every event, in frame order."""
    out = []
    for e in events:
        out.append({"label": e["label"], "edge": "start", "frame": e["start"], "ramp": e["ramp"], "event": e})
        if e["end"] < total_frames:
            out.append({"label": e["label"], "edge": "end", "frame": e["end"], "ramp": 0, "event": e})
    return sorted(out, key=lambda c: c["frame"])


def attribute(points: list[dict], items: list[dict], window: int) -> tuple[list[list[dict]], list[dict]]:
    """Assign each item (a signal or trigger, with "frame") to the latest change point at most `window`
    frames (plus the ramp) before it. Returns (items per change point, unattributed items)."""
    per = [[] for _ in points]
    loose = []
    for it in items:
        best = None
        for i, c in enumerate(points):
            if c["frame"] <= it["frame"] < c["frame"] + c["ramp"] + window:
                best = i
        (per[best] if best is not None else loose).append(it)
    return per, loose


def describe_event(e: dict, scene_names: list[str]) -> str:
    parts = []
    if e["scene"]:
        parts.append(f"scene {scene_names[e['scene']]}")
    if e["window"] is not None:
        parts.append(f"{e['window'][0]:g}-{e['window'][1]:g} eV x {e['scale']:g}")
    if e["ramp"]:
        parts.append(f"ramp over {e['ramp']} frames")
    return ", ".join(parts) or "nothing"


def signal_table(points: list[dict], signals: list[dict], triggers: list[dict], plan: dict, scene_names: list[str],
                 window: int) -> tuple[list[dict], dict]:
    """Per change point: what fired (named statistics, scan bins), what the logic did, the first trigger."""
    info = {st["name"]: st.get("info", {}) for st in plan["statistics"]}
    per_sig, loose_sig = attribute(points, signals, window)
    per_trig, loose_trig = attribute(points, triggers, window)
    rows = []
    for c, sigs, trigs in zip(points, per_sig, per_trig):
        named = [s for s in sigs if info.get(s["statistic"], {}).get("kind") != "scan"]
        scan = [s for s in sigs if info.get(s["statistic"], {}).get("kind") == "scan"]
        row = {"label": c["label"], "edge": c["edge"], "frame": c["frame"],
               "change": describe_event(c["event"], scene_names), "signals": [], "scan": None, "triggers": []}
        for s in named:
            row["signals"].append({"statistic": s["statistic"], "rule": s["rule"], "direction": s["direction"],
                                   "delay_frames": s["frame"] - c["frame"], "disposition": s.get("disposition", ""),
                                   "onset_error_frames": s["onset_estimate"] - c["frame"]})
        if scan:
            wins = [info[s["statistic"]]["window_eV"] for s in scan]
            row["scan"] = {"bins": len(scan), "first_delay_frames": min(s["frame"] for s in scan) - c["frame"],
                           "range_eV": [min(w[0] for w in wins), max(w[1] for w in wins)],
                           "dispositions": sorted({s.get("disposition", "") for s in scan}),
                           "directions": sorted({int(s["direction"]) for s in scan})}
        for t in trigs:
            row["triggers"].append({"statistic": t.get("coincidence") or t["statistic"], "rule": t["rule"],
                                    "delay_frames": t["frame"] - c["frame"]})
        rows.append(row)
    return rows, {"signals": loose_sig, "triggers": loose_trig}


def attach_captures(rows, captures):
    """For each change point, the capture that holds its frame (or None)."""
    for r in rows:
        inside = [c for c in captures if c["start"] <= r["frame"] <= c["end"]]
        r["capture"] = None
        if inside:
            c = inside[0]
            r["capture"] = {"index": c["index"], "frames": c["end"] - c["start"] + 1,
                            "frames_before_change": r["frame"] - c["start"]}


def format_table(rows: list[dict]) -> str:
    lines = ["| change point | frame | what changed | fires (frames after the change) | triggers and capture |", "|---|---|---|---|---|"]
    for r in rows:
        fires = [f"{s['statistic']} {s['rule']} {'+' if s['direction'] > 0 else '-'} {s['delay_frames']}"
                 + (f" ({s['disposition']})" if s["disposition"] not in ("", "trigger") else "") for s in r["signals"]]
        if r["scan"]:
            sc = r["scan"]
            fires.append(f"scan: {sc['bins']} bins in {sc['range_eV'][0]:g}-{sc['range_eV'][1]:g} eV, first {sc['first_delay_frames']}"
                         + (f" ({', '.join(sc['dispositions'])})" if sc["dispositions"] != ["trigger"] else ""))
        real = [t for t in r["triggers"] if t["rule"] != "periodic"]
        trig = (f"first: {real[0]['statistic']} ({real[0]['rule']}) at {real[0]['delay_frames']}; {len(real)} in all"
                if real else "none")
        if r.get("capture"):
            trig += f"; capture {r['capture']['index']} holds {r['capture']['frames_before_change']} frames before it"
        elif real:
            trig += "; no capture holds the change"
        lines.append(f"| {r['label']} {r['edge']} | {r['frame']} | {r['change'] if r['edge'] == 'start' else 'back to baseline'} "
                     f"| {'; '.join(fires) or 'none'} | {trig} |")
    return "\n".join(lines)
