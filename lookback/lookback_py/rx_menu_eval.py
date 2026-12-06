"""Evaluate a trigger-menu run: what fired at each scheduled change, what was captured, and what it cost.

    python lookback_py/rx_menu_eval.py --run RUN_DIR --model MODEL_DIR --out OUT [--title TEXT]
    python lookback_py/rx_menu_eval.py --sim SIM_DIR --events EVENTS.json --model MODEL_DIR --out OUT

RUN_DIR is a receiver run (scripts/run_rx_lookback.sh: config.yaml, daqiri.log, lookback_report.json,
dump/proj.f64 and dump/extra.f64). SIM_DIR is the output of menu_sim.py (features.f64, sim.json), the same
menu without a GPU. MODEL_DIR is rx_model.py's output.

Checks and results:
  * replay: the Python reference engine and logic, fed the recorded features, must give exactly the
    run's fires, triggers and tunings (frames, statistics, rules, directions, onsets; values to 1e-9);
  * GPU against host: with lookback.engine "both" the receiver compares the GPU engine's events with the
    host engine's for every bucket and counts the differences (reported, must be 0);
  * the table of fires and triggers per change point (start and end of every event), fires that belong
    to no change point, and for each change point whether a capture holds it;
  * GPU and host time per bucket for the reduction, for the extra features and the engine, and for the
    host side.
Writes summary.json, summary.md, fig_menu_timeline.png (every named statistic against time with its
fires) and fig_menu_scan.png (the scan bins against energy and time).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py import menu_eval  # noqa: E402
from lookback_py.engine_check import compare, run_reference  # noqa: E402
from lookback_py.trigger_ref import CusumEngine  # noqa: E402

BLUE, ORANGE, GRAY, RED, GREEN, INK = "#2a6fdb", "#e8833a", "#8a8f98", "#c8414b", "#3f9e5a", "#222222"
FIRE_EXACT = ("frame", "statistic", "rule", "direction", "onset_estimate")
FIRE_APPROX = ("z", "g", "baseline", "sigma", "value", "k", "h")


def load_run(run: Path, n_feat: int, K: int) -> dict:
    import yaml
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    rep = json.loads((run / "lookback_report.json").read_text())
    proj = np.fromfile(run / "dump" / "proj.f64", dtype=np.float64).reshape(-1, K)
    feat = proj
    if n_feat > K:
        extra = np.fromfile(run / "dump" / "extra.f64", dtype=np.float64).reshape(-1, n_feat - K)
        feat = np.concatenate([proj, extra], axis=1)
    caps = [{"index": c["index"], "start": c["start"], "end": c["end"], "triggers": len(c["triggers"]),
             "bytes_written": c.get("bytes_written", 0)} for c in rep["capture_list"]]
    log = menu_eval.parse_log((run / "daqiri.log").read_text()) if (run / "daqiri.log").exists() else {}
    return {"features": feat, "signals": rep["signals"], "triggers": rep["trigger_list"], "tunings": rep["tunings"],
            "captures": caps, "events": cfg["synthetic"].get("spectrum", {}).get("events", []), "report": rep,
            "receiver": log}


def load_sim(sim: Path, events_path: str, n_feat: int) -> dict:
    d = json.loads((sim / "sim.json").read_text())
    feat = np.fromfile(sim / "features.f64", dtype=np.float64).reshape(-1, n_feat)
    return {"features": feat, "signals": d["signals"], "triggers": d["triggers"], "tunings": d["tunings"],
            "captures": d["captures"], "events": json.loads(Path(events_path).read_text()), "report": None,
            "receiver": {}}


def rolling(v: np.ndarray, n: int) -> np.ndarray:
    if len(v) < n:
        return v
    c = np.cumsum(np.insert(v, 0, 0.0))
    out = np.full(len(v), np.nan)
    out[n - 1:] = (c[n:] - c[:-n]) / n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--sim")
    ap.add_argument("--events", help="with --sim: the events file given to menu_sim.py")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--attribute-frames", type=int, default=3000)
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    if bool(a.run) == bool(a.sim):
        raise SystemExit("give --run or --sim")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    model = Path(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((model / "plan" / "plan.json").read_text())
    K = len(plan["projections"])
    n_feat = K + len(plan.get("features", []))
    data = load_run(Path(a.run), n_feat, K) if a.run else load_sim(Path(a.sim), a.events, n_feat)
    feat = data["features"]
    nframes = feat.shape[0]
    scene_names = [line.split()[2] for line in (model / "model" / "model.txt").read_text().splitlines()
                   if line.startswith("scene ")]
    info = {st["name"]: st.get("info", {}) for st in plan["statistics"]}
    fps = data["receiver"].get("frames_per_s")

    # --- replay: the reference engine on the recorded features ------------------------------------
    ref = run_reference(plan, feat)
    bad = compare("fires", ref["signals"], data["signals"], FIRE_EXACT + ("disposition",), FIRE_APPROX)
    bad += compare("triggers", ref["triggers"], data["triggers"], FIRE_EXACT)
    bad += compare("tunings", ref["tunings"], data["tunings"], ("frame", "statistic"), ("k", "h", "mu", "sigma"))
    replay = {"fires": len(data["signals"]), "triggers": len(data["triggers"]), "tunings": len(data["tunings"]),
              "differences": bad}

    # --- what fired at each change point ----------------------------------------------------------
    events = menu_eval.load_events(data["events"], nframes)
    points = menu_eval.change_points(events, nframes)
    rows, loose = menu_eval.signal_table(points, data["signals"], data["triggers"], plan, scene_names,
                                         a.attribute_frames)
    caps = data["captures"]
    menu_eval.attach_captures(rows, caps)
    loose_fires = [s for s in loose["signals"]]
    loose_triggers = [t for t in loose["triggers"] if t["rule"] != "periodic"]
    periodic = [t for t in data["triggers"] if t["rule"] == "periodic"]
    held = sum(1 for t in data["triggers"] if t.get("held"))

    # --- cost -------------------------------------------------------------------------------------
    rep = data["report"]
    cost = None
    if rep:
        cost = {"engine": rep.get("engine"), "engine_mismatches": rep.get("engine_mismatches"),
                "event_overflows": rep.get("event_overflows"), "statistics": rep.get("statistics"),
                "extra_features": rep.get("extra_features"),
                "bucket_reduce_ms": rep.get("bucket_reduce_ms"), "bucket_trigger_ms": rep.get("bucket_trigger_ms"),
                "bucket_engine_host_ms": rep.get("bucket_engine_host_ms"), "bucket_host_ms": rep.get("bucket_host_ms"),
                "bucket_gpu_ms": rep.get("bucket_gpu_ms"), "handoff_to_decision_ms": rep.get("handoff_to_decision_ms"),
                "frames_per_bucket": rep.get("frames_per_bucket"), "capture_frames": rep.get("capture_frames"),
                "capture_bytes_written": rep.get("capture_bytes_written"), "staging_waits": rep.get("staging_waits")}

    summary = {"frames": nframes, "receiver": data["receiver"], "replay": replay, "cost": cost, "table": rows,
               "unattributed_fires": loose_fires, "unattributed_triggers": loose_triggers,
               "periodic_triggers": len(periodic), "held_triggers": held, "captures": caps,
               "statistics": len(plan["statistics"]), "scan_bins": sum(1 for i in info.values() if i.get("kind") == "scan")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    # --- traces for the figures -------------------------------------------------------------------
    eng = CusumEngine(plan, trace=True)
    for f in range(nframes):
        eng.process(f, feat[f])
    names = [p.name for p in eng.params]
    named = [i for i, n in enumerate(names) if info[n].get("kind") != "scan"]
    scan = [i for i, n in enumerate(names) if info[n].get("kind") == "scan"]

    def trace(i):
        t = np.array(eng.trace[i], dtype=float)
        return t[:, 0], t[:, 1]

    def standardized(i):
        fr, x = trace(i)
        first = x[fr < int(plan["cusum"]["warmup_frames"])]
        return fr, (x - first.mean()) / first.std()

    span_color = "#eef0f3"
    fig, axes = plt.subplots(len(named), 1, figsize=(12, 1.25 * len(named) + 1.2), sharex=True)
    axes = np.atleast_1d(axes)
    marks = {"trigger": BLUE, "veto": INK, "vetoed": GRAY, "member": ORANGE, "quiet": ORANGE}
    for ax, i in zip(axes, named):
        fr, zs = standardized(i)
        m = eng.params[i].m
        n_roll = max(1, 256 // m)
        for e in events:
            ax.axvspan(e["start"], e["end"], color=span_color, lw=0)
        ax.plot(fr, zs, lw=0.4, color=GRAY, alpha=0.5)
        ax.plot(fr, rolling(zs, n_roll), lw=1.4, color=INK)
        lim = max(4.0, float(np.nanpercentile(np.abs(rolling(zs, n_roll)), 99.5)) * 1.25)
        ax.set_ylim(-lim, lim)
        for s in data["signals"]:
            if s["statistic"] == names[i]:
                ax.plot([s["frame"]], [0.8 * lim * (1 if s["direction"] > 0 else -1)],
                        "v" if s["direction"] < 0 else "^", color=marks.get(s.get("disposition", "trigger"), BLUE),
                        ms=6, mec="white", mew=0.6)
        ax.axhline(0, color=GRAY, lw=0.6)
        ax.set_ylabel(names[i], rotation=0, ha="right", va="center", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.2, axis="x")
    for e in events:
        axes[0].text(0.5 * (e["start"] + e["end"]), 1.04, e["label"], transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", fontsize=8, color=INK)
    axes[-1].set_xlabel("frame" + (f" ({fps:.0f} frames/s)" if fps else ""))
    handles = [Line2D([], [], color=INK, lw=1.4, label="value in sigmas of one sample, 256-frame mean"),
               Line2D([], [], marker="^", color=BLUE, lw=0, ms=6, label="fire that triggered (up / down)"),
               Line2D([], [], marker="^", color=ORANGE, lw=0, ms=6, label="fire that only counts in a coincidence"),
               Line2D([], [], marker="^", color=INK, lw=0, ms=6, label="veto"),
               Line2D([], [], marker="^", color=GRAY, lw=0, ms=6, label="vetoed")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.suptitle(a.title or "Trigger menu: every named statistic against time", fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(out / "fig_menu_timeline.png", dpi=140)
    plt.close(fig)

    if scan:
        centers = np.array([0.5 * sum(info[names[i]]["window_eV"]) for i in scan])
        m = eng.params[scan[0]].m
        n_roll = max(1, 256 // m)
        fr = trace(scan[0])[0]
        img = np.array([rolling(standardized(i)[1], n_roll) for i in scan])
        order = np.argsort(centers)
        fig, ax = plt.subplots(figsize=(12, 4.8))
        step = float(np.median(np.diff(np.sort(centers)))) if len(centers) > 1 else 1.0
        pm = ax.imshow(img[order], aspect="auto", origin="lower", cmap="RdBu_r", vmin=-3, vmax=3,
                       extent=(fr[0], fr[-1], centers.min() - step / 2, centers.max() + step / 2), interpolation="nearest")
        for s in data["signals"]:
            if info[s["statistic"]].get("kind") == "scan":
                ax.plot([s["frame"]], [0.5 * sum(info[s["statistic"]]["window_eV"])], ".",
                        color=INK if s.get("disposition", "trigger") == "trigger" else GRAY, ms=4)
        for e in events:
            ax.axvline(e["start"], color=INK, lw=0.6, ls=":")
            ax.axvline(e["end"], color=INK, lw=0.6, ls=":")
            ax.text(0.5 * (e["start"] + e["end"]), 1.01, e["label"], transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=8)
        ax.set_xlabel("frame" + (f" ({fps:.0f} frames/s)" if fps else ""))
        ax.set_ylabel("bin centre (eV)")
        cb = fig.colorbar(pm, ax=ax, pad=0.01)
        cb.set_label("bin fraction, sigmas of one sample (256-frame mean)", fontsize=8)
        ax.plot([], [], ".", color=INK, label="bin fired")
        ax.plot([], [], ".", color=GRAY, label="bin fired, vetoed")
        ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.12))
        fig.suptitle((a.title + ": " if a.title else "") + f"scan of {len(scan)} bins, each with its own CUSUM", fontsize=11,
                     x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / "fig_menu_scan.png", dpi=140)
        plt.close(fig)

    # --- summary.md -------------------------------------------------------------------------------
    lines = [f"# {a.title or 'Trigger menu run'}", ""]
    rc = data["receiver"]
    if rc:
        lines += [f"- Receiver: {rc.get('completed_Gbps', 0):.1f} Gb/s, {rc.get('frames', nframes)} frames in "
                  f"{rc.get('elapsed_s', 0):.1f} s, {rc.get('incomplete', 0)} incomplete frames, {rc.get('pool_drops', 0)} pool drops."]
    lines += [f"- Menu: {len(named)} named statistics, {len(scan)} scan bins, "
              f"{len(plan.get('logic', {}).get('coincidences', []))} coincidences, "
              f"{len(plan.get('logic', {}).get('vetoes', []))} vetoes.",
              f"- Replay: the Python reference on the recorded features gives the run's {replay['fires']} fires, "
              f"{replay['triggers']} triggers and {replay['tunings']} tunings with {replay['differences']} differences."]
    if cost:
        tr, rd, hs, eh = (cost["bucket_trigger_ms"], cost["bucket_reduce_ms"], cost["bucket_host_ms"],
                          cost["bucket_engine_host_ms"])
        lines += [f"- Engine: {cost['engine']}; GPU and host engines differed on {cost['engine_mismatches']} events; "
                  f"{cost['event_overflows']} event overflows.",
                  f"- Per {cost['frames_per_bucket']}-frame bucket: reduction {rd['p50']:.3f} ms, extra features and engine "
                  f"on the GPU {tr['p50']:.3f} ms (p99 {tr['p99']:.3f}); host side {hs['p50']:.3f} ms"
                  + (f", of which the host engine {eh['p50']:.3f} ms" if eh and eh.get("p50") else "") + ".",
                  f"- Handed over to decided: p50 {cost['handoff_to_decision_ms']['p50']:.2f} ms, p99 "
                  f"{cost['handoff_to_decision_ms']['p99']:.2f} ms."]
    lines += [f"- Triggers: {len(data['triggers'])} ({len(periodic)} periodic, {held} inside a hold-off); captures: "
              f"{len(caps)}, {sum(c['end'] - c['start'] + 1 for c in caps)} frames.",
              f"- Fires outside every change point: {len(loose_fires)}; triggers: {len(loose_triggers)}.", "",
              menu_eval.format_table(rows), ""]
    for s in loose_fires:
        lines.append(f"- unattributed fire: frame {s['frame']}, {s['statistic']}, {s['rule']}, "
                     f"{'up' if s['direction'] > 0 else 'down'} ({s.get('disposition', '')})")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
