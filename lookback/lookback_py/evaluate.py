"""Evaluate the look-back prototype.

Usage:
    python lookback_py/evaluate.py --run RUN_DIR [--gpu RUN_DIR/gpu] [--bench 'GLOB'] [--out results]

Checks (written to OUT/summary.json and OUT/summary.md):
  * GPU recorder vs the NumPy reference: spectra (bit-identical?), projections,
    alignment offsets, X-ray hot pixels, triggers, capture windows; and the
    Python trigger engine run on the GPU's projections vs the GPU's triggers;
  * captured raw frames vs the source frames, byte for byte, and the capture
    spectra snapshots vs the reference spectra;
  * detection against the scripted events: delay, onset estimate, and how many
    frames before the onset the capture holds;
  * benchmark reports (lookback_bench --report).
Figures: fig_statistics.png, fig_cusum.png, fig_events.png, fig_bench.png.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.plan import load_plan  # noqa: E402
from lookback_py.trigger_ref import RUN, CusumEngine, run_trigger  # noqa: E402

# Reference palette (dataviz skill): categorical slots in fixed order, inks, status.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CRITICAL = "#dc3c3d"
WASH = "#cce3fd"


def load_results(d: Path, ncol: int, k: int) -> dict:
    return {
        "spectra": np.fromfile(d / "spectra.f32", dtype=np.float32).reshape(-1, ncol),
        "proj": np.fromfile(d / "proj.f64", dtype=np.float64).reshape(-1, k),
        "delta": np.fromfile(d / "delta.f64", dtype=np.float64),
        "hot": np.fromfile(d / "hot.u32", dtype=np.uint32),
        "triggers": json.loads((d / "triggers.json").read_text()),
    }


def trig_key(t: dict) -> tuple:
    return (t["frame"], t["statistic"], t["rule"], t["direction"], t["onset_estimate"])


def parity(plan, ref, gpu, ref_caps, gpu_caps, run: Path, cap_dir: Path, truth) -> dict:
    n = min(len(ref["spectra"]), len(gpu["spectra"]))
    out = {"frames_compared": int(n)}
    rs, gs = ref["spectra"][:n], gpu["spectra"][:n]
    diff = rs != gs
    out["spectra_values"] = int(rs.size)
    out["spectra_mismatches"] = int(diff.sum())
    out["spectra_max_abs_diff"] = float(np.abs(rs.astype(np.float64) - gs).max())
    rp, gp = ref["proj"][:n], gpu["proj"][:n]
    rel = np.abs(rp - gp) / np.maximum(np.abs(rp), 1e-300)
    out["proj_max_rel_diff"] = {p["name"]: float(rel[:, i].max()) for i, p in enumerate(plan["projections"])}
    out["delta_max_abs_diff_eV"] = float(np.abs(ref["delta"][:n] - gpu["delta"][:n]).max())
    out["hot_pixels_ref"] = int(ref["hot"][:n].sum())
    out["hot_pixels_gpu"] = int(gpu["hot"][:n].sum())
    out["hot_per_frame_identical"] = bool(np.array_equal(ref["hot"][:n], gpu["hot"][:n]))
    rk = [trig_key(t) for t in ref["triggers"]]
    gk = [trig_key(t) for t in gpu["triggers"]]
    out["triggers_ref"] = len(rk)
    out["triggers_gpu"] = len(gk)
    out["triggers_identical"] = rk == gk
    py_on_gpu, _ = run_trigger(plan, gpu["proj"][:n])
    out["python_engine_on_gpu_projections_identical"] = [trig_key(t) for t in py_on_gpu] == gk
    out["trigger_value_max_abs_diff"] = (
        float(max(abs(a["value"] - b["value"]) for a, b in zip(py_on_gpu, gpu["triggers"]))) if gk else 0.0)
    rw = [(c["start"], c["end"]) for c in ref_caps]
    gw = [(c["start"], c["end"]) for c in gpu_caps]
    out["capture_windows_identical"] = rw == gw
    # Raw bytes and spectra snapshots of every capture.
    frames = np.memmap(run / "frames.u16", dtype=np.uint16, mode="r",
                       shape=(truth["frames"], truth["height"], truth["width"]))
    caps = []
    for c in gpu_caps:
        rec = {"index": c["index"], "start": c["start"], "end": c["end"], "frames": c["frames"]}
        f = cap_dir / f"capture_{c['index']:03d}.u16"
        if f.exists():
            cap = np.memmap(f, dtype=np.uint16, mode="r").reshape(-1, truth["height"], truth["width"])
            same = cap.shape[0] == c["frames"]
            bad = 0
            for s in range(0, min(cap.shape[0], c["frames"]), 64):
                e = min(s + 64, cap.shape[0])
                eq = (cap[s:e] == frames[c["start"] + s:c["start"] + e]).all(axis=(1, 2))
                bad += int((~eq).sum())
            rec["raw_frames_identical"] = bool(same and bad == 0)
            rec["raw_frames_mismatched"] = bad
            sf = cap_dir / f"capture_{c['index']:03d}_spectra.f32"
            snap = np.fromfile(sf, dtype=np.float32).reshape(-1, plan["spectrum"]["columns"])
            rec["spectra_frames"] = int(snap.shape[0])
            rec["spectra_range"] = [c["spectra_start"], c["spectra_end"]]
            rec["spectra_identical_to_reference"] = bool(
                np.array_equal(snap, ref["spectra"][c["spectra_start"]:c["spectra_end"] + 1]))
        caps.append(rec)
    out["captures"] = caps
    return out


def attribute(triggers: list[dict], events: list[dict]) -> dict:
    """Map each trigger to the event (onset <= trigger frame) whose onset is closest to its onset estimate."""
    out = {}
    for i, t in enumerate(triggers):
        cands = [e for e in events if e["onset_frame"] <= t["frame"]]
        out[i] = min(cands, key=lambda e: abs(e["onset_frame"] - t["onset_estimate"]))["id"] if cands else None
    return out


def detection(triggers: list[dict], captures: list[dict], events: list[dict]) -> dict:
    owner = attribute(triggers, events)
    rows = []
    for e in events:
        mine = [t for i, t in enumerate(triggers) if owner[i] == e["id"]]
        row = {"id": e["id"], "type": e["type"], "class": e["class"], "onset": e["onset_frame"],
               "story": e["story"], "detected": bool(mine)}
        if mine:
            first = min(mine, key=lambda t: t["frame"])
            row.update({
                "first_trigger_frame": first["frame"], "delay_frames": first["frame"] - e["onset_frame"],
                "statistic": first["statistic"], "rule": first["rule"],
                "onset_estimate": first["onset_estimate"],
                "onset_error_frames": first["onset_estimate"] - e["onset_frame"],
                "statistics_fired": sorted({t["statistic"] for t in mine}),
                "triggers": len(mine)})
            cap = next((c for c in captures if c["start"] <= first["frame"] <= c["end"]), None)
            if cap is not None:
                row["capture"] = cap["index"]
                row["capture_frames_before_onset"] = e["onset_frame"] - cap["start"]
                row["capture_holds_onset"] = cap["start"] <= e["onset_frame"] <= cap["end"]
        rows.append(row)
    unattributed = [t for i, t in enumerate(triggers) if owner[i] is None]
    return {"events": rows, "unattributed_triggers": unattributed}


# ---------------------------------------------------------------------------- figures

def _style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def _events_and_captures(ax, events, captures, label=False):
    for c in captures:
        ax.axvspan(c["start"], c["end"], color=WASH, alpha=0.55, lw=0)
    for e in events:
        ax.axvline(e["onset_frame"], color=INK2, lw=0.8, ls=(0, (4, 3)))
        if label:
            ax.text(e["onset_frame"], 1.02, e["id"], transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=8, color=INK)


STAT_UNITS = {"zlp_fraction": ("ZLP fraction", 1.0), "lowloss_fraction": ("low-loss fraction", 1.0),
              "zlp_centroid_eV": ("ZLP centroid (eV)", 1.0), "li_k_fraction": ("Li K fraction (%)", 100.0),
              "ti_l_fraction": ("Ti L fraction (%)", 100.0), "o_k_fraction": ("O K fraction (%)", 100.0),
              "mn_l_fraction": ("Mn L fraction (%)", 100.0), "mn_l3_centroid_eV": ("Mn L3 centroid (eV)", 1.0)}


def fig_statistics(plt, plan, engine, triggers, captures, events, path):
    stats = plan["statistics"]
    fig, axes = plt.subplots(len(stats), 1, figsize=(11, 1.55 * len(stats) + 0.8), sharex=True)
    for i, (ax, st) in enumerate(zip(axes, stats)):
        tr = np.array(engine.trace[i], dtype=np.float64)
        label, scale = STAT_UNITS.get(st["name"], (st["name"], 1.0))
        _events_and_captures(ax, events, captures, label=(i == 0))
        ax.plot(tr[:, 0], tr[:, 1] * scale, color=BLUE, lw=0.6, label="statistic per sample")
        run = tr[:, 7] == RUN
        mu = np.where(run, tr[:, 2], np.nan) * scale
        ax.plot(tr[:, 0], mu, color=ORANGE, lw=1.5, label="baseline (EWMA)")
        mine = [t for t in triggers if t["statistic"] == st["name"]]
        if mine:
            ax.plot([t["frame"] for t in mine], [t["value"] * scale for t in mine], ls="none", marker="v",
                    ms=7, color=CRITICAL, mec="white", mew=0.8, label="trigger")
        lo, hi = np.nanpercentile(tr[:, 1] * scale, [0.5, 99.5])
        pad = 0.15 * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel(label, fontsize=8, color=INK2, rotation=0, ha="right", va="center")
        _style(ax)
    axes[-1].set_xlabel("frame", color=INK2, fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    for ax in axes[1:]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    from matplotlib.patches import Patch
    handles.append(Patch(color=WASH, alpha=0.55))
    labels.append("captured raw frames")
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Trigger statistics on the GPU projections (dashed lines: scripted event onsets)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_cusum(plt, plan, engine, triggers, captures, events, path):
    stats = plan["statistics"]
    h = float(plan["cusum"]["h"])
    fig, axes = plt.subplots(len(stats), 1, figsize=(11, 1.35 * len(stats) + 0.8), sharex=True)
    for i, (ax, st) in enumerate(zip(axes, stats)):
        tr = np.array(engine.trace[i], dtype=np.float64)
        _events_and_captures(ax, events, captures, label=(i == 0))
        if st.get("cusum", True):
            ax.plot(tr[:, 0], tr[:, 5], color=BLUE, lw=1.0, label="g+ (upward)")
            ax.plot(tr[:, 0], -tr[:, 6], color=ORANGE, lw=1.0, label="-g- (downward)")
            ax.axhline(h, color=INK2, lw=0.8, ls=(0, (2, 2)))
            ax.axhline(-h, color=INK2, lw=0.8, ls=(0, (2, 2)))
            ax.set_ylim(-1.35 * h, 1.35 * h)
        else:
            z = np.clip(tr[:, 4], -40, 40)
            ax.plot(tr[:, 0], z, color=AQUA, lw=0.8, label="z (fast rule only)")
            fz = float(plan["cusum"]["fast_z"])
            ax.axhline(fz, color=INK2, lw=0.8, ls=(0, (2, 2)))
            ax.axhline(-fz, color=INK2, lw=0.8, ls=(0, (2, 2)))
            ax.set_ylim(-45, 45)
        mine = [t for t in triggers if t["statistic"] == st["name"]]
        for t in mine:
            ax.plot([t["frame"]], [np.sign(t["direction"]) * 1.2 * h if st.get("cusum", True) else 40],
                    ls="none", marker="v" if t["direction"] > 0 else "^", ms=7, color=CRITICAL, mec="white",
                    mew=0.8, label="trigger")
        ax.set_ylabel(st["name"], fontsize=8, color=INK2, rotation=0, ha="right", va="center")
        _style(ax)
    axes[-1].set_xlabel("frame", color=INK2, fontsize=9)
    seen, handles, labels = set(), [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in seen:
                seen.add(ll)
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle(f"CUSUM statistics (dotted: threshold h = {h:g}; the ZLP centroid uses the fast rule |z| > "
                 f"{plan['cusum']['fast_z']:g})", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_events(plt, plan, spectra, truth_frames, expected, detected_per_frame, events, path):
    disp = plan["spectrum"]["dispersion_eV"]
    zc = plan["spectrum"]["zlp_column"]
    E = (np.arange(spectra.shape[1]) - zc) * disp
    views = {"thickness_step": (-5, 80), "transient": (-5, 80), "edge_scale": (520, 600),
             "energy_jump": (-3, 3), "white_line_change": (630, 665)}
    fig, axes = plt.subplots(1, len(events), figsize=(3.2 * len(events), 3.4))
    st_idx = truth_frames["state_index"]
    for ax, e in zip(np.atleast_1d(axes), events):
        on = e["onset_frame"]
        if e["type"] == "transient":
            before = spectra[on - 256:on]
            after = spectra[on:on + e.get("duration_frames", 4)]
        else:
            before = spectra[on - 256:on]
            after = spectra[on + 32:on + 288]
        d = after.mean(axis=0) - before.mean(axis=0)
        se = np.sqrt(after.var(axis=0) / len(after) + before.var(axis=0) / len(before))
        lo, hi = views.get(e["type"], (E[0], E[-1]))
        sel = (E >= lo) & (E <= hi)
        rebin = 4 if e["type"] in ("edge_scale", "white_line_change") else 1
        x, y, s = E[sel], d[sel], se[sel]
        if rebin > 1:
            m = len(x) // rebin * rebin
            x = x[:m].reshape(-1, rebin).mean(1)
            y = y[:m].reshape(-1, rebin).sum(1)
            s = np.sqrt((s[:m] ** 2).reshape(-1, rebin).sum(1))
        ax.fill_between(x, y - s, y + s, color=BLUE, alpha=0.18, lw=0)
        ax.plot(x, y, color=BLUE, lw=1.2, label="measured (after - before)")
        sa = st_idx[min(on + 40, len(st_idx) - 1)] if e["type"] != "transient" else st_idx[on + 1]
        sb = st_idx[on - 1]
        if sa != sb:
            exp = (expected[sa] - expected[sb]) * detected_per_frame
            xe, ye = E[sel], exp[sel]
            if rebin > 1:
                m = len(xe) // rebin * rebin
                xe = xe[:m].reshape(-1, rebin).mean(1)
                ye = ye[:m].reshape(-1, rebin).sum(1)
            ax.plot(xe, ye, color=ORANGE, lw=1.2, ls=(0, (4, 2)), label="truth (expected)")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_title(f"{e['id']} {e['type'].replace('_', ' ')}", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("energy loss (eV)", fontsize=8, color=INK2)
        _style(ax)
    np.atleast_1d(axes)[0].set_ylabel(f"electrons / frame / {disp * 1:.2f} eV column (x rebin)", fontsize=8,
                                      color=INK2)
    handles, labels = [], []
    for ax in np.atleast_1d(axes):
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("What each event changes in the spectrum (mean of 256 frames after - 256 before; band: +-1 s.e.)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(path, dpi=140)
    plt.close(fig)


BENCH_GROUPS = [  # label suffix -> heading, in display order
    ("quiet", "No events: nothing to capture"),
    ("sparse_write", "Sparse events, captures written to disk"),
    ("events", "Stress: events in every 1,024 frames"),
    ("events_write", "Stress, captures written to disk"),
    ("dual_quiet", "Both GPUs at once: no events"),
    ("dual_sparse_write", "Both GPUs at once: sparse events, captures written"),
]


def bench_group(r: dict) -> str:
    label = r.get("label", "")
    for key, _ in sorted(BENCH_GROUPS, key=lambda g: -len(g[0])):
        if label.endswith("_" + key):
            return key
    return "other"


def bench_name(r: dict) -> str:
    src = "host -> GPU copy" if r["source"] == "h2d" else "GPU-resident"
    name = f"{src}, " + (f"{r['rate_target_GBps']:g} GB/s" if r["rate_target_GBps"] else "max rate")
    name += f", ring {r['ring_buckets']}" if "injections" in r else ""
    return name + (f", GPU {r.get('device', 0)}" if bench_group(r).startswith("dual_") else "")


def bench_duty(r: dict) -> float:
    return r.get("capture_duty", r["capture_frames"] / r["frames"])


def bench_order(reports: list[dict]) -> list[dict]:
    gi = {g: i for i, (g, _) in enumerate(BENCH_GROUPS)}
    return sorted(reports, key=lambda r: (gi.get(bench_group(r), 99), r["source"] != "h2d",
                                          r["rate_target_GBps"] or 1e9, r.get("ring_buckets", 0), r.get("device", 0)))


def fig_bench(plt, reports, path):
    if not reports:
        return
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    heads = dict(BENCH_GROUPS)
    rows, last = [], None
    for r in bench_order(reports):
        if bench_group(r) != last:
            last = bench_group(r)
            rows.append(("head", heads.get(last, last)))
        rows.append(("run", r))
    ys = np.arange(len(rows))[::-1].astype(float)
    runs = [(y, p) for (kind, p), y in zip(rows, ys) if kind == "run"]
    ry = [y for y, _ in runs]
    fig, (a1, a2, a4, a3) = plt.subplots(1, 4, figsize=(14, 0.36 * len(rows) + 1.7), sharey=True,
                                         gridspec_kw={"width_ratios": [1.35, 1.1, 0.75, 0.75]})
    a1.barh(ry, [r["achieved_GBps"] for _, r in runs], height=0.62, color=BLUE)
    for y, r in runs:
        if r["rate_target_GBps"] > 0:
            a1.plot([r["rate_target_GBps"]] * 2, [y - 0.42, y + 0.42], color=INK, lw=1.6)
        a1.text(r["achieved_GBps"] + 0.3, y, f"{r['achieved_GBps']:.2f}", va="center", fontsize=8, color=INK)
    a1.set_yticks(ry, [bench_name(r) for _, r in runs], fontsize=8, color=INK)
    for (kind, p), y in zip(rows, ys):
        if kind == "head":
            a1.text(-0.02, y, p, transform=a1.get_yaxis_transform(), ha="right", va="center", fontsize=8.5,
                    fontweight="bold", color=INK, clip_on=False)
    a1.set_xlim(0, max(r["achieved_GBps"] for _, r in runs) * 1.15)
    a1.set_xlabel("frame data rate (GB/s)", fontsize=8, color=INK2)
    a1.legend([Patch(color=BLUE), Line2D([], [], color=INK, lw=1.6)], ["achieved", "paced target"],
              frameon=False, fontsize=8, loc="lower right")
    _style(a1)
    a1.grid(False, axis="y")
    p50 = [r["decision_latency_ms"]["p50"] for _, r in runs]
    p99 = [r["decision_latency_ms"]["p99"] for _, r in runs]
    a2.hlines(ry, p50, p99, color=AXIS, lw=2)
    a2.plot(p50, ry, "o", ms=6.5, color=BLUE, mec="white", mew=0.8, label="p50")
    a2.plot(p99, ry, "o", ms=6.5, color=ORANGE, mec="white", mew=0.8, label="p99")
    a2.set_xscale("log")
    lo, hi = min(0.6, 0.8 * min(p50)), max(15.0, 1.3 * max(p99))  # keep every dot inside the axis
    ticks = [t for t in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500) if lo <= t <= hi]
    a2.set_xlim(lo, hi)
    a2.set_xticks(ticks, [f"{t:g}" for t in ticks])
    a2.xaxis.set_minor_formatter(plt.NullFormatter())
    a2.set_xlabel("decision latency per bucket (ms, log scale)", fontsize=8, color=INK2)
    a2.legend(frameon=False, fontsize=8, loc="lower right")
    _style(a2)
    a2.grid(False, axis="y")
    late = [100 * r["late_buckets"] / (r["frames"] // r["frames_per_bucket"]) for _, r in runs]
    a4.barh(ry, late, height=0.62, color=BLUE)
    for y, v in zip(ry, late):
        a4.text(v + 2, y, f"{v:.0f}%" if v >= 10 or v == 0 else f"{v:.1f}%", va="center", fontsize=8, color=INK)
    a4.set_xlim(0, 125)
    a4.set_xlabel("buckets late by > 1 period (%)", fontsize=8, color=INK2)
    _style(a4)
    a4.grid(False, axis="y")
    duty = [100 * bench_duty(r) for _, r in runs]
    a3.barh(ry, duty, height=0.62, color=BLUE)
    for y, d in zip(ry, duty):
        a3.text(d + 2, y, f"{d:.0f}%" if d >= 10 or d == 0 else f"{d:.1f}%", va="center", fontsize=8, color=INK)
    a3.set_xlim(0, 140)
    a3.set_xlabel("raw frames captured (% of streamed)", fontsize=8, color=INK2)
    _style(a3)
    a3.grid(False, axis="y")
    gpu = reports[0].get("gpu", "")
    fig.suptitle(f"Recorder throughput, trigger latency and capture load ({gpu})", x=0.01, ha="left",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------- report

def md_table(rows: list[list], head: list[str]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--gpu", default=None, help="directory with dump/ and captures/ from lookback_bench")
    ap.add_argument("--bench", default=None, help="glob of lookback_bench --report JSON files")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args(argv)
    run = Path(args.run)
    gpu_dir = Path(args.gpu) if args.gpu else run / "gpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    plan, _, _ = load_plan(run / "plan")
    truth = json.loads((run / "truth.json").read_text())
    tf = np.load(run / "truth_frames.npz")
    ncol, k = plan["spectrum"]["columns"], len(plan["projections"])
    ref = load_results(run / "ref", ncol, k)
    ref_caps = json.loads((run / "ref" / "captures.json").read_text())
    gpu = load_results(gpu_dir / "dump", ncol, k)
    gpu_caps = json.loads((gpu_dir / "captures" / "captures.json").read_text())
    events = truth["events"]

    summary = {"run": str(run), "frames": truth["frames"], "plan": {
        "calibration": plan.get("calibration"), "cusum": plan["cusum"], "capture": plan["capture"]}}
    summary["parity"] = parity(plan, ref, gpu, ref_caps, gpu_caps, run, gpu_dir / "captures", truth)
    summary["detection"] = detection(gpu["triggers"], gpu_caps, events)
    summary["captures"] = [{"index": c["index"], "start": c["start"], "end": c["end"], "frames": c["frames"],
                            "triggers": [f"{t['frame']}:{t['statistic']}" for t in c["triggers"]],
                            "t_open_to_written_s": round(c["t_written"] - c["t_opened"], 3) if c["t_written"] else None}
                           for c in gpu_caps]
    reports = []
    if args.bench:
        for f in sorted(glob.glob(args.bench)):
            reports.append(json.loads(Path(f).read_text()))
    summary["bench"] = reports

    engine = CusumEngine(plan, trace=True)
    run_trigger(plan, gpu["proj"], engine)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "axes.titleweight": "normal"})
    fig_statistics(plt, plan, engine, gpu["triggers"], gpu_caps, events, out / "fig_statistics.png")
    fig_cusum(plt, plan, engine, gpu["triggers"], gpu_caps, events, out / "fig_cusum.png")
    expected = np.load(run / "expected_stitched.npy")
    fig_events(plt, plan, gpu["spectra"], tf, expected, truth["detected_electrons_per_frame_mean"], events,
               out / "fig_events.png")
    fig_bench(plt, reports, out / "fig_bench.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    # Markdown tables for the README.
    p = summary["parity"]
    md = ["## Parity: CUDA recorder vs NumPy reference", "",
          md_table([
              ["stitched spectra", f"{p['spectra_values']:,} values", "bit-identical" if p["spectra_mismatches"] == 0
               else f"{p['spectra_mismatches']} differ (max {p['spectra_max_abs_diff']:.3g})"],
              ["projections (float64)", f"{k} per frame", f"max relative diff {max(p['proj_max_rel_diff'].values()):.1e}"],
              ["ZLP alignment offset", "per frame", f"max diff {p['delta_max_abs_diff_eV']:.1e} eV"],
              ["X-ray hot pixels", f"{p['hot_pixels_gpu']:,}", "identical per frame" if p["hot_per_frame_identical"]
               else f"ref {p['hot_pixels_ref']}"],
              ["triggers", f"{p['triggers_gpu']}", "identical" if p["triggers_identical"] else "DIFFER"],
              ["capture windows", f"{len(gpu_caps)}", "identical" if p["capture_windows_identical"] else "DIFFER"],
              ["captured raw frames", f"{sum(c['frames'] for c in gpu_caps):,}",
               "byte-identical to source" if all(c.get("raw_frames_identical") for c in p["captures"]) else "DIFFER"],
              ["capture spectra snapshots", f"{sum(c.get('spectra_frames', 0) for c in p['captures']):,} spectra",
               "identical to reference" if all(c.get("spectra_identical_to_reference") for c in p["captures"])
               else "DIFFER"],
          ], ["quantity", "count", "result"]), ""]
    rows = []
    for r in summary["detection"]["events"]:
        if r["detected"]:
            rows.append([r["id"], r["type"].replace("_", " "), r["onset"], r["first_trigger_frame"], r["delay_frames"],
                         f"{r['statistic']} ({r['rule']})", r["onset_error_frames"],
                         r.get("capture", "-"), r.get("capture_frames_before_onset", "-"),
                         ", ".join(s for s in r["statistics_fired"])])
        else:
            rows.append([r["id"], r["type"], r["onset"], "missed", "-", "-", "-", "-", "-", "-"])
    md += ["## Detection of the scripted events", "",
           md_table(rows, ["event", "type", "onset", "first trigger", "delay (frames)", "statistic (rule)",
                           "onset estimate error", "capture", "frames kept before onset", "all statistics fired"]),
           "", f"Triggers not attributable to any event: {len(summary['detection']['unattributed_triggers'])}", ""]
    if reports:
        rows = []
        for r in bench_order(reports):
            rows.append([r.get("label", ""), r["source"], f"{r['rate_target_GBps']:g}" if r["rate_target_GBps"] else "max",
                         f"{r['achieved_GBps']:.2f}", f"{r['achieved_fps']:.0f}", f"{r['late_buckets']} / {r['frames'] // r['frames_per_bucket']}",
                         f"{r['bucket_gpu_ms']['p50']:.2f}", f"{r['decision_latency_ms']['p50']:.2f}",
                         f"{r['decision_latency_ms']['p99']:.2f}", f"{r['decision_latency_ms']['max']:.2f}",
                         r["triggers"], r["captures"], f"{100 * bench_duty(r):.1f}%",
                         f"{r['capture_bytes_copied'] / 1e9:.1f}", f"{r['capture_bytes_written'] / 1e9:.1f}",
                         f"{r['producer_wait_ms']['max']:.1f}"])
        md += ["## Benchmarks", "",
               md_table(rows, ["run", "source", "target GB/s", "achieved GB/s", "frames/s", "late buckets",
                               "GPU ms/bucket p50", "latency p50 ms", "p99 ms", "max ms", "triggers", "captures",
                               "frames captured", "GB copied", "GB written", "max producer wait ms"]), ""]
        sparse = [r for r in bench_order(reports) if "injections" in r]
        if sparse:
            rows = [[r["label"], r["injections"], f"{r['entries_detected']} / {r['injections']}",
                     f"{r['entry_delay_frames']['p50']:.0f} / {r['entry_delay_frames']['max']:.0f}",
                     f"{r['exits_detected']} / {r['exits']}", f"{r['entries_captured']} / {r['injections']}",
                     r["unattributed_triggers"], f"{r['capture_bytes_written'] / 1e9:.1f}",
                     f"{r['staging_wait_s']:.2f}"] for r in sparse]
            md += ["## Sparse-event runs: detection at speed", "",
                   md_table(rows, ["run", "excursions", "entries detected", "entry delay p50 / max (frames)",
                                   "exits detected", "entries inside a capture", "unattributed triggers",
                                   "GB written", "staging wait (s)"]), ""]
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
