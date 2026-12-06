"""Evaluate a receiver run with the look-back recorder (scripts/run_rx_lookback.sh).

    python lookback_py/rx_evaluate.py --run RUN_DIR --model MODEL_DIR [--captures CAP_DIR] --out OUT_DIR

Reads the run's config.yaml (event schedule), lookback_report.json (+ .buckets.csv), dump/proj.f64,
daqiri.log and nvidia_smi.csv, the model's plan and scenes, and the captures. Writes:

    summary.json, summary.md     rates, latency, one row per event step (entry or exit), false alarms
    fig_rx_timeline.png          watched statistic, events, triggers, CUSUM, captures
    fig_rx_capture.png           a raw frame and the spectrum before/after a trigger, from a capture
    fig_rx_latency.png           per-bucket decision latency and GPU time over the run

Attribution: every event entry and exit changes each watched statistic by a known relative amount
(computed from the model's scenes). A trigger is a detection of the latest earlier step, at most
--attribute-frames before it, that moves its statistic in the trigger's direction by at least a
quarter of the statistic's nominal change and was not detected yet. Every other trigger is a false
alarm. The expected delay of a step comes from the CUSUM tuning in effect at that moment
(Siegmund's approximation of the run length for the step's size in the engine's own sigma units).

Replay check: the Python reference engine (trigger_ref.py) is run on the recorder's dumped projections
and must fire on exactly the frames the receiver did.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.trigger_ref import RUN, CusumEngine, cusum_arl  # noqa: E402

BLUE, ORANGE, GRAY, RED, GREEN, INK = "#2a6fdb", "#e8833a", "#8a8f98", "#c8414b", "#3f9e5a", "#222222"


def load_events(cfg: dict, total_frames: int) -> list[dict]:
    out = []
    for e in cfg["synthetic"].get("spectrum", {}).get("events", []) or []:
        every = int(e.get("every_frames", 0))
        count = int(e.get("count", 0 if every else 1))
        reps = count if count else (max(0, (total_frames - int(e["start_frame"])) // every + 1) if every else 1)
        for r in range(reps):
            start = int(e["start_frame"]) + r * every
            if start >= total_frames:
                break
            out.append({"label": e.get("label", "") + (f"#{r}" if reps > 1 else ""), "start": start,
                        "end": start + int(e["frames"]), "scene": int(e.get("scene", 0)),
                        "window": e.get("window_eV"), "scale": float(e.get("scale", 1.0))})
    return sorted(out, key=lambda e: e["start"])


def stitched_from_raw(raw: np.ndarray, lw: int, lanes: int, zw: int) -> np.ndarray:
    s = raw[..., :lw].copy()
    for lane in range(1, lanes):
        s += raw[..., lane * lw:(lane + 1) * lw]
    return np.concatenate([s, raw[..., zw:]], axis=-1)


def window_weights(centers: np.ndarray, disp: float, lo: float, hi: float) -> np.ndarray:
    a = centers - 0.5 * disp
    return np.clip(np.minimum(a + disp, hi) - np.maximum(a, lo), 0.0, None) / disp


def parse_log(text: str) -> dict:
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--captures", default=None, help="capture directory (default RUN/captures)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attribute-frames", type=int, default=3000,
                    help="a trigger at most this many frames after an event step can be a detection of it")
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    run, model = Path(a.run), Path(a.model)
    caps = Path(a.captures) if a.captures else run / "captures"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    rep = json.loads((run / "lookback_report.json").read_text())
    plan = json.loads((model / "plan" / "plan.json").read_text())
    mtxt = dict(line.split(None, 1) for line in (model / "model" / "model.txt").read_text().splitlines()
                if line and not line.startswith("#") and not line.startswith("scene "))
    log = parse_log((run / "daqiri.log").read_text())
    K = len(plan["projections"])
    proj = np.fromfile(run / "dump" / "proj.f64", dtype=np.float64).reshape(-1, K)
    nframes = proj.shape[0]
    fps = log.get("frames_per_s", 1.0)
    events = load_events(cfg, nframes)
    triggers = rep["trigger_list"]
    captures = rep["capture_list"]
    tunings = rep["tunings"]

    # --- the watched statistics' values for every event, from the model's scenes --------------------
    W, lw, lanes, zw = int(mtxt["width"]), int(mtxt["zlp_lane_width"]), int(mtxt["zlp_lanes"]), int(mtxt["zlp_width"])
    disp, zcol = float(mtxt["dispersion_eV"]), float(mtxt["zlp_column"])
    scenes = np.fromfile(model / "model" / "scenes.f32", dtype=np.float32).reshape(-1, W).astype(np.float64)
    stitched = stitched_from_raw(scenes, lw, lanes, zw)
    centers = (np.arange(stitched.shape[1]) - zcol) * disp
    pw = {p["name"]: window_weights(centers, disp, *p["window_eV"]) for p in plan["projections"]}
    names = [p["name"] for p in plan["projections"]]
    stats = plan["statistics"]
    by_name = {st["name"]: st for st in stats}
    watched = [st for st in stats if st.get("change", 0) > 0] or stats

    def stat_value(st: dict, spec: np.ndarray) -> float:
        return float((spec * pw[names[st["num_index"]]]).sum() / (spec * pw[names[st["den_index"]]]).sum())

    def event_spectrum(e: dict | None) -> np.ndarray:
        if e is None:
            return stitched[0]
        s = stitched[e["scene"]].copy()
        if e["window"]:
            lo, hi = e["window"]
            s[(centers >= lo) & (centers < hi)] *= e["scale"]
        return s

    def min_rel(name: str) -> float:
        ch = float(by_name[name].get("change", 0.0))
        return 0.25 * ch if ch > 0 else 0.01

    base_spec = event_spectrum(None)
    steps = []
    for i, e in enumerate(events):
        rel = {st["name"]: stat_value(st, event_spectrum(e)) / stat_value(st, base_spec) - 1.0 for st in watched}
        e["rel"] = rel
        steps.append({"event": i, "kind": "entry", "frame": e["start"], "rel": rel, "detected": {}})
        if e["end"] < nframes:
            steps.append({"event": i, "kind": "exit", "frame": e["end"], "detected": {},
                          "rel": {k: 1.0 / (1.0 + v) - 1.0 for k, v in rel.items()}})
    steps.sort(key=lambda s: s["frame"])

    # --- replay the trigger with the Python reference on the dumped projections --------------------
    eng = CusumEngine(plan, trace=True)
    ref_triggers = []
    for f in range(nframes):
        ref_triggers += eng.process(f, proj[f])
    key = lambda t: (t["frame"], t["statistic"], t["rule"], t["direction"], t["onset_estimate"])  # noqa: E731
    replay_match = [key(t) for t in ref_triggers] == [key(t) for t in triggers]
    run_frames = {p.name: sum(1 for row in eng.trace[i] if row[7] == RUN) * p.m for i, p in enumerate(eng.params)}

    # --- attribute triggers to steps -------------------------------------------------------------
    # Only the most recent step that moves the trigger's statistic can be detected by it.
    false_alarms = []
    for t in triggers:
        name = t["statistic"]
        cand = [s for s in steps if s["frame"] <= t["frame"] and name in s["rel"] and abs(s["rel"][name]) >= min_rel(name)]
        s = cand[-1] if cand else None
        if (s is not None and t["frame"] - s["frame"] <= a.attribute_frames
                and np.sign(s["rel"][name]) == t["direction"] and name not in s["detected"]):
            s["detected"][name] = t
            t["_detection"] = True
        else:
            false_alarms.append(t)
            t["_detection"] = False
    # An exit is a change for the trigger only if it had relearned its baseline at the event's level,
    # i.e. if it detected the entry.
    entry_seen = {s["event"]: set(s["detected"]) for s in steps if s["kind"] == "entry"}

    def expected_delay(name: str, frame: int, rel: float):
        """What the tuning in effect predicts for a step: mean frames from the step to the trigger (plus any
        learning left), with the k, h and shift (in sigmas) it used."""
        us = [u for u in tunings if u["statistic"] == name]
        prev = [u for u in us if u["frame"] <= frame]
        u, wait = (prev[-1], 0) if prev else (None, 0)
        if u is not None and any(t["statistic"] == name and u["frame"] < t["frame"] <= frame for t in triggers):
            u = None  # learning again when the step happens
        if u is None:
            nxt = [v for v in us if v["frame"] > frame]
            if not nxt:
                return None
            u, wait = nxt[0], nxt[0]["frame"] - frame
        delta = abs(rel) * abs(u["mu"]) / u["sigma"]
        m = by_name[name]["frames_per_sample"]
        return {"statistic": name, "frames": wait + cusum_arl(u["k"], u["h"], delta) * m, "k": u["k"], "h": u["h"],
                "delta": delta, "wait_frames": wait, "frames_per_sample": m}

    rows = []
    for s in steps:
        e = events[s["event"]]
        rels = s["rel"]
        expect = [n for n, r in rels.items() if abs(r) >= min_rel(n)
                  and (s["kind"] == "entry" or n in entry_seen.get(s["event"], set()))]
        preds = [p for p in (expected_delay(n, s["frame"], rels[n]) for n in expect) if p is not None]
        best = min(preds, key=lambda p: p["frames"]) if preds else None
        row = {"event": e["label"], "step": s["kind"], "frame": s["frame"],
               "change": (f"scene {e['scene']} " if e["scene"] else "") +
                         (f"[{e['window'][0]:g}, {e['window'][1]:g}) eV x{e['scale']:g}" if e["window"] else ""),
               "relative_change": rels, "should_trigger": bool(expect),
               "entry_missed": s["kind"] == "exit" and not expect and any(abs(r) >= min_rel(n) for n, r in rels.items()),
               "expected_delay_frames": best["frames"] if best else None, "prediction": best,
               "captured": any(c["start"] <= s["frame"] <= c["end"] for c in captures)}
        det = sorted(s["detected"].values(), key=lambda t: t["frame"])
        if det:
            t = det[0]
            row.update({"trigger_frame": t["frame"], "statistic": t["statistic"], "rule": t["rule"],
                        "delay_frames": t["frame"] - s["frame"], "delay_ms": (t["frame"] - s["frame"]) / fps * 1e3,
                        "onset_error_frames": t["onset_estimate"] - s["frame"]})
        rows.append(row)

    # --- latency and GPU load ---------------------------------------------------------------------
    with open(str(run / "lookback_report.json") + ".buckets.csv") as f:
        bk = list(csv.DictReader(f))
    t_hand = np.array([float(b["t_handoff"]) for b in bk])
    t_dec = np.array([float(b["t_decided"]) for b in bk])
    gpu_ms = np.array([float(b["gpu_ms"]) for b in bk])
    lat_ms = (t_dec - t_hand) * 1e3
    smi = []
    if (run / "nvidia_smi.csv").exists():
        with open(run / "nvidia_smi.csv") as f:
            r = csv.reader(f)
            next(r, None)
            for row in r:
                try:
                    smi.append([float(row[1]), float(row[2]), float(row[3]), float(row[4])])
                except (ValueError, IndexError):
                    pass
    smi = np.array(smi) if smi else np.zeros((0, 4))
    busy = smi[smi[:, 0] > 5] if len(smi) else smi

    budget = float(plan["cusum"].get("false_alarm_frames", 0.0))
    learn = plan["cusum"]
    summary = {
        "run": str(run), "title": a.title, "receiver": log, "frames": nframes,
        "bucket_frames": rep["frames_per_bucket"], "ring_buckets": rep["ring_buckets"],
        "ring_GB": rep["ring_buckets"] * rep["frames_per_bucket"] * rep["frame_bytes"] / 1e9,
        "lookback_frames": (rep["ring_buckets"] - rep["max_inflight"]) * rep["frames_per_bucket"],
        "lookback_ms": (rep["ring_buckets"] - rep["max_inflight"]) * rep["frames_per_bucket"] / fps * 1e3,
        "device_GB": rep["device_bytes"] / 1e9, "pinned_GB": rep["pinned_bytes"] / 1e9,
        "handoff_to_decision_ms": rep["handoff_to_decision_ms"], "bucket_gpu_ms": rep["bucket_gpu_ms"],
        "ring_copy_ms": rep["ring_copy_ms"], "producer_wait_ms": rep["producer_wait_ms"],
        "learning": {k: learn[k] for k in ("warmup_frames", "relearn_frames", "settle_frames")},
        "false_alarm_budget_frames": budget,
        "frames_watched": run_frames,
        "expected_false_alarms": (sum(run_frames[s["name"]] for s in watched) / len(watched) / budget) if budget else None,
        "triggers": len(triggers), "detections": len(triggers) - len(false_alarms),
        "false_alarms": [{k: t[k] for k in ("frame", "statistic", "rule", "direction", "onset_estimate", "k", "h")}
                         for t in false_alarms],
        "captures": len(captures), "capture_frames": rep["capture_frames"],
        "capture_GB_written": rep["capture_bytes_written"] / 1e9, "staging_waits": rep["staging_waits"],
        "replay_matches_receiver": replay_match, "reference_triggers": len(ref_triggers),
        "steps": rows, "tunings": tunings,
        "gpu_util_mean_pct": float(busy[:, 0].mean()) if len(busy) else None,
        "gpu_mem_used_MiB_max": float(smi[:, 2].max()) if len(smi) else None,
        "gpu_power_mean_W": float(busy[:, 3].mean()) if len(busy) else None,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    # --- summary.md -------------------------------------------------------------------------------
    hd = rep["handoff_to_decision_ms"]
    L = [f"# {a.title or run.name}", "",
         f"Receiver: {log.get('frames', 0)} frames in {log.get('elapsed_s', 0):.1f} s, "
         f"{log.get('completed_Gbps', 0):.1f} Gb/s ({fps:.0f} frames/s of 1024x3840), "
         f"incomplete {log.get('incomplete')}, pool drops {log.get('pool_drops')}, max lag {log.get('max_lag_ms')} ms.",
         f"Recorder: ring {rep['ring_buckets']} x {rep['frames_per_bucket']} frames ({summary['ring_GB']:.1f} GB), "
         f"look-back {summary['lookback_frames']} frames ({summary['lookback_ms']:.0f} ms); bucket handed over -> "
         f"decided p50 {hd['p50']:.2f} ms, p99 {hd['p99']:.2f} ms, max {hd['max']:.2f} ms; "
         f"GPU reduction p50 {rep['bucket_gpu_ms']['p50']:.2f} ms/bucket; "
         f"producer waits max {rep['producer_wait_ms']['max']:.3f} ms.",
         f"Captures: {len(captures)} ({rep['capture_frames']} frames, {summary['capture_GB_written']:.1f} GB written), "
         f"staging waits {rep['staging_waits']}.",
         f"Replay: the Python reference engine on the dumped projections "
         f"{'fires on the same frames' if replay_match else 'DIFFERS'} ({len(ref_triggers)} vs {len(triggers)} triggers).",
         f"Trigger: {', '.join(s['name'] + ' (' + format(100 * s.get('change', 0), 'g') + ' % change)' for s in watched)}; "
         f"learning {learn['warmup_frames']} frames at start, {learn['relearn_frames']} after each trigger "
         f"(+{learn['settle_frames']} settle); false-alarm budget one per {budget:.0e} frames "
         f"-> {summary['expected_false_alarms'] or 0:.3f} expected in this run, {len(false_alarms)} seen.",
         "", "| event | step | change of the watched statistics | expected delay (frames) | trigger "
         "| delay (frames / ms) | onset error (frames) | captured |", "|---|---|---|---|---|---|---|---|"]
    short = lambda n: n[:-len("_fraction")] if n.endswith("_fraction") else n  # noqa: E731
    for r in rows:
        ed = f"{r['expected_delay_frames']:.0f}" if r["expected_delay_frames"] is not None else "-"
        if "trigger_frame" in r:
            tr = f"{r['trigger_frame']}" + (f" ({short(r['statistic'])})" if len(watched) > 1 else "")
            dl, oe = f"{r['delay_frames']} / {r['delay_ms']:.0f}", f"{r['onset_error_frames']:+d}"
        else:
            tr = "missed" if r["should_trigger"] else ("- (entry missed)" if r["entry_missed"] else "none (correct)")
            dl, oe = "", ""
        ch = ", ".join(f"{short(n)} {100 * v:+.1f} %" for n, v in r["relative_change"].items())
        L.append(f"| {r['event']} | {r['step']} | {ch} | {ed} | {tr} | {dl} | {oe} | {'yes' if r['captured'] else 'no'} |")
    if false_alarms:
        L += ["", "False alarms: " + "; ".join(
            f"frame {t['frame']} ({t['statistic']}, {t['rule']}, {'up' if t['direction'] > 0 else 'down'}, "
            f"k {t['k']:.3f}, h {t['h']:.2f})" for t in false_alarms) + "."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    # --- figure: timeline ------------------------------------------------------------------------
    nst = len(watched)
    fig, axes = plt.subplots(2 * nst, 1, figsize=(12, 3.2 + 2.8 * nst), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.0] * nst})
    t_end = nframes / fps
    for j, st in enumerate(watched):
        ax, axg = axes[2 * j], axes[2 * j + 1]
        m = st["frames_per_sample"]
        n = nframes // m
        num = proj[:n * m, st["num_index"]].reshape(n, m).sum(1)
        den = proj[:n * m, st["den_index"]].reshape(n, m).sum(1)
        x0 = stat_value(st, base_spec)
        ts = (np.arange(n) * m + m - 1) / fps
        ax.plot(ts, 100 * (num / den / x0 - 1), lw=0.4, color=GRAY, alpha=0.6)
        k = 32
        ax.plot(ts[k - 1:], 100 * (np.convolve(num, np.ones(k), "valid") / np.convolve(den, np.ones(k), "valid") / x0 - 1),
                lw=1.2, color=INK)
        for e in events:
            inside = abs(e["rel"][st["name"]]) >= min_rel(st["name"])
            col = BLUE if inside else ORANGE
            ax.axvspan(e["start"] / fps, e["end"] / fps, color=col, alpha=0.12, lw=0)
            ax.hlines(100 * e["rel"][st["name"]], e["start"] / fps, e["end"] / fps, colors=col, linestyles="--", lw=1.4)
            if len(events) <= 12:
                ax.text((e["start"] + e["end"]) / 2 / fps, 33, e["label"], ha="center", va="top", fontsize=8, color=INK,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.0), zorder=6)
        for t in triggers:
            if t["statistic"] != st["name"]:
                continue
            col = GREEN if t["_detection"] else RED
            ax.axvline(t["frame"] / fps, color=col, lw=0.9, alpha=0.8)
            ax.plot(t["frame"] / fps, 24 if t["direction"] > 0 else -24, marker="^" if t["direction"] > 0 else "v",
                    color=col, ms=8, ls="none", zorder=5)
        for c in captures:
            ax.axvspan(c["start"] / fps, c["end"] / fps, ymin=0.0, ymax=0.035, color="#444", lw=0)
        ax.set_ylim(-34, 34)
        ax.set_ylabel(f"{st['name']}\nvs baseline (%)")
        ax.grid(alpha=0.25)
        handles = [Line2D([], [], color=GRAY, lw=1, label=f"per sample ({m} frames)"),
                   Line2D([], [], color=INK, lw=1.2, label=f"mean of {k} samples"),
                   Line2D([], [], color=BLUE, ls="--", lw=1.4, label="event, inside the window"),
                   Line2D([], [], color=ORANGE, ls="--", lw=1.4, label="event, outside"),
                   Line2D([], [], color=GREEN, marker="^", ls="none", label="trigger: detection"),
                   Line2D([], [], color=RED, marker="v", ls="none", label="trigger: false alarm"),
                   Patch(color="#444", label="frames captured")]
        if j == 0:
            fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), fontsize=7.5, ncol=7,
                       frameon=False)
        tr = [row for row in eng.trace[stats.index(st)] if row[7] == RUN]
        hs = [u for u in tunings if u["statistic"] == st["name"]]
        hmax = max([u["h"] for u in hs] + [1.0])
        if tr:
            tf = np.array([row[0] for row in tr], dtype=float)
            gp, gn = np.array([row[5] for row in tr]), -np.array([row[6] for row in tr])
            gap = np.where(np.diff(tf) > m)[0] + 1  # break the lines where the statistic was learning
            tf, gp, gn = (np.insert(v, gap, np.nan) for v in (tf, gp, gn))
            axg.plot(tf / fps, gp, lw=0.8, color=BLUE, label="g+ (rise)")
            axg.plot(tf / fps, gn, lw=0.8, color=ORANGE, label="-g- (fall)")
        ends = sorted([t["frame"] for t in triggers if t["statistic"] == st["name"]])
        for u in hs:
            stop = next((f for f in ends if f > u["frame"]), nframes)
            axg.hlines([u["h"], -u["h"]], u["frame"] / fps, stop / fps, colors=GRAY, linestyles=":", lw=1.2,
                       label="±h (threshold)" if u is hs[0] else None)
        axg.set_ylim(-1.7 * hmax, 1.7 * hmax)
        axg.set_ylabel("CUSUM (σ)")
        axg.grid(alpha=0.25)
        if j == 0:
            axg.legend(loc="upper left", fontsize=7.5, ncol=3, frameon=False)
    axes[-1].set_xlabel("time (s)")
    axes[-1].set_xlim(0, t_end)
    fig.suptitle(a.title or "Look-back trigger in the receiver", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.935))
    fig.savefig(out / "fig_rx_timeline.png", dpi=140)
    plt.close(fig)

    # --- figure: capture contents ------------------------------------------------------------------
    rises = {t["frame"] for t in triggers if t["_detection"] and t["direction"] > 0}
    cap = next((c for c in captures if any(t["frame"] in rises for t in c["triggers"])),
               captures[0] if captures else None)
    if cap is not None and (caps / f"capture_{cap['index']:03d}.u16").exists():
        i = cap["index"]
        t0 = cap["triggers"][0]
        H, Wd = cap["height"], cap["width"]
        raw = np.memmap(caps / f"capture_{i:03d}.u16", dtype=np.uint16, mode="r").reshape(-1, H, Wd)
        spec = np.fromfile(caps / f"capture_{i:03d}_spectra.f32", dtype=np.float32).reshape(-1, cap["columns"])
        fr = np.arange(spec.shape[0]) + cap["spectra_start"]
        onset = t0["onset_estimate"]
        sel_b = (fr < onset) & (fr >= onset - 2048)
        sel_a = (fr >= onset) & (fr <= cap["end"])
        before, after = spec[sel_b].mean(0), spec[sel_a].mean(0)
        fig = plt.figure(figsize=(12, 7.5))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])
        ax = fig.add_subplot(gs[0, :])
        ped = np.fromfile(model / "plan" / "pedestal.f32", dtype=np.float32).reshape(H, Wd)
        img = raw[min(len(raw) - 1, t0["frame"] - cap["start"])].astype(np.float32) - ped
        im = ax.imshow(np.log10(np.clip(img, 1, None)), aspect="auto", cmap="magma", interpolation="nearest",
                       vmin=1.0, vmax=3.4)
        fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03, label="log10 ADU")
        ax.set_title(f"capture {i}: raw frame {t0['frame']} (the trigger frame) minus pedestal; the capture holds "
                     f"frames {cap['start']}-{cap['end']} ({cap['frames']} frames, {cap['bytes_written'] / 1e9:.2f} GB)",
                     fontsize=9)
        ax.set_xlabel("column (0-767: four ZLP lanes; 768-3839: core loss)")
        ax.set_ylabel("row")
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.semilogy(centers, np.clip(before, 1e-3, None), lw=0.8, color=GRAY, label=f"before onset ({sel_b.sum()} frames)")
        ax2.semilogy(centers, np.clip(after, 1e-3, None), lw=0.8, color=BLUE, label=f"after onset ({sel_a.sum()} frames)")
        ax2.set_xlabel("energy loss (eV)")
        ax2.set_ylabel("electrons / column / frame")
        ax2.legend(fontsize=8, frameon=False)
        ax2.set_title("stitched spectrum from the recorder (capture sidecar)", fontsize=9)
        ax3 = fig.add_subplot(gs[1, 1])
        sel = (centers > 500) & (centers < 720)
        kk = 8
        sm = lambda v: np.convolve(v, np.ones(kk) / kk, "same")  # noqa: E731
        ax3.plot(centers[sel], sm(before)[sel], lw=1, color=GRAY, label="before")
        ax3.plot(centers[sel], sm(after)[sel], lw=1, color=BLUE, label="after")
        for p in plan["projections"]:
            if any(p["name"] == names[s["num_index"]] for s in watched):
                ax3.axvspan(*p["window_eV"], color=GREEN, alpha=0.12, lw=0, label=f"watched window ({p['name']})")
        for e in events:
            if e["window"] and e["start"] <= t0["frame"] <= e["end"] + a.attribute_frames:
                ax3.axvspan(*e["window"], ymin=0.96, ymax=1.0, color=ORANGE, lw=0, label=f"window of {e['label']}")
        ax3.set_xlabel("energy loss (eV)")
        ax3.set_ylabel(f"electrons / column / frame ({kk}-column mean)")
        ax3.legend(fontsize=8, frameon=False)
        ax3.set_title("O K and Mn L2,3 region", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "fig_rx_capture.png", dpi=130)
        plt.close(fig)

    # --- figure: latency -------------------------------------------------------------------------
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw={"width_ratios": [3, 1]})
    tt = t_hand - t_hand[0]
    ax.plot(tt, lat_ms, lw=0.6, color=INK, label="bucket handed over -> decided")
    ax.plot(tt, gpu_ms, lw=0.6, color=BLUE, label="GPU: reduction + results to host")
    for c in captures:
        ax.axvspan(c["t_opened"] - t_hand[0], c["t_written"] - t_hand[0], color=ORANGE, alpha=0.18, lw=0)
    ax.set_xlabel("time (s); shaded: capture opened -> written to disk")
    ax.set_ylabel(f"ms per {rep['frames_per_bucket']}-frame bucket")
    ax.set_ylim(0, max(5.0, float(lat_ms.max()) * 1.08))
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    axh.hist(lat_ms, bins=60, color=INK)
    axh.set_yscale("log")
    axh.set_xlabel("handed over -> decided (ms)")
    axh.set_ylabel("buckets")
    fig.tight_layout()
    fig.savefig(out / "fig_rx_latency.png", dpi=130)
    plt.close(fig)
    print(f"wrote {out}/summary.json, summary.md, figures")


if __name__ == "__main__":
    main()
