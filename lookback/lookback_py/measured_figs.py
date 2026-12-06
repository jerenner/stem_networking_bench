"""Explanatory figures of the trigger on measured frames (for slides and a short description).

    python -I lookback_py/measured_figs.py --engine-test cpp/engine_test --out results/measured/figs

Needs the prepared data (data/measured/{lmto,chip_a}, with work/ for the raw-frame figure) and the plans
written by measured_study.py (results/measured/{lmto,chip_a}/plan).

  fig_what_it_sees.png   one measured Chip A frame, its spectrum, and the windows the menu watches
  fig_trigger_example.png   a 10 % change at the Chip A edge, made of real electrons: statistic, CUSUM, capture
  fig_lmto_examples.png  LMTO: a real change between bursts (zero-loss position), and a weak change found by the scan
  examples.json          the numbers behind the three figures
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lookback_py import measured_study as ms  # noqa: E402
from lookback_py.model import load_config  # noqa: E402
from lookback_py.trigger_ref import CusumEngine, stat_params  # noqa: E402

MS = ms.FRAME_S * 1e3            # ms per frame
INK, MUTED, GRID = "#1f2933", "#7b8794", "#d9dee4"
BLUE, ORANGE, BAND, SAVED = "#2f6fb7", "#c2571a", "#dbe7f5", "#f3c9a5"


def style(ax, grid=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


class Data:
    def __init__(self, name: str):
        self.name = name
        self.cfg = load_config(ROOT / "configs" / f"measured_{name}.json")
        self.m = self.cfg["measured"]
        self.dir = ROOT / "data" / "measured" / name
        self.plan_dir = ROOT / "results" / "measured" / name / "plan"
        self.plan = json.loads((self.plan_dir / "plan.json").read_text())
        self.fx = ms.Features(self.plan)
        self.spectra = np.load(self.dir / "spectra.npy")
        self.frames = json.loads((self.dir / "frames.json").read_text())
        self.cap = np.array([r["capture"] for r in self.frames])
        quiet = self.m.get("quiet_captures", self.m["beam_captures"])
        self.pool = np.nonzero(np.isin(self.cap, quiet))[0]
        self.feat_all, self.delta_all = self.fx(self.spectra)
        self.feat = self.feat_all[self.pool]
        self.params = stat_params(self.plan)
        self.names = [st["name"] for st in self.plan["statistics"]]

    def samples(self, feat: np.ndarray, name: str):
        """Per-sample value of a statistic and the last frame of each sample."""
        i = self.names.index(name)
        st = self.plan["statistics"][i]
        m = int(st["frames_per_sample"])
        n = len(feat) // m
        num = feat[:n * m, st["num_index"]].reshape(n, m).sum(1)
        den = feat[:n * m, st["den_index"]].reshape(n, m).sum(1)
        return num / den, (np.arange(n) + 1) * m - 1, m, self.params[i].power

    def engine(self, engine_test: str, feat: np.ndarray) -> dict:
        ms.AUX_DIR = self.dir / "plan"
        with tempfile.TemporaryDirectory() as tmp:
            return ms.run_engine(engine_test, self.plan_dir, feat, Path(tmp))


def cusum_trace(D: Data, feat: np.ndarray, name: str) -> np.ndarray:
    """The reference engine's own trace of one statistic: rows (frame, x, mu, sigma, z, g+, g-, mode)."""
    eng = CusumEngine(D.plan, trace=True)
    for f in range(len(feat)):
        eng.process(f, feat[f])
    return np.array(eng.trace[D.names.index(name)], dtype=np.float64)


def tuning_before(d: dict, name: str, frame: int) -> dict:
    return [t for t in d["tunings"] if t["statistic"] == name and t["frame"] <= frame][-1]


def first_after(items: list[dict], frame: int, **match) -> dict | None:
    for s in sorted(items, key=lambda s: s["frame"]):
        if s["frame"] >= frame and all(s.get(k) == v for k, v in match.items()):
            return s
    return None


def capture_holding(d: dict, frame: int) -> dict:
    return next(c for c in d["captures"] if c["start"] <= frame <= c["end"])


def inverse(v, power):
    return np.exp(v) if power == 0.0 else np.abs(v) ** (1.0 / power) if power != 1.0 else v


def timeline(ax_x, ax_c, D: Data, feat, d, name, onset, t_lo, t_hi, unit, scale, label, y_fmt=None):
    """Statistic per sample and its CUSUM around a change at frame `onset`; x axis in ms from the change."""
    x, last, m, power = D.samples(feat, name)
    tune = tuning_before(d, name, onset)
    fire = first_after(d["signals"], onset, statistic=name)
    trig = first_after(d["triggers"], onset)
    cap = capture_holding(d, trig["frame"])
    sel = (last >= onset + t_lo) & (last <= onset + t_hi)
    t = (last - onset) * MS
    mu = inverse(tune["mu"], power) * scale
    lo, hi = inverse(tune["mu"] - tune["sigma"], power) * scale, inverse(tune["mu"] + tune["sigma"], power) * scale
    style(ax_x)
    ax_x.axhspan(lo, hi, color=BAND, lw=0)
    ax_x.axhline(mu, color=MUTED, lw=1)
    ax_x.plot(t[sel], x[sel] * scale, "o-", ms=3.5, lw=1.1, color=BLUE)
    ax_x.set_ylabel(f"{label} ({unit})", color=INK, fontsize=10)
    tr = cusum_trace(D, feat, name)
    tr = tr[(tr[:, 0] > tune["frame"]) & (tr[:, 0] <= fire["frame"]) & np.isfinite(tr[:, 5])]
    way_up = fire["direction"] > 0
    c, h = (tr[:, 5], tune["h"]) if way_up else (tr[:, 6], tune["h_down"])
    crossed = tr[np.nonzero(c > h)[0][0], 0] if (c > h).any() else None
    style(ax_c)
    upto = (tr[:, 0] >= onset + t_lo)
    ax_c.plot((tr[upto, 0] - onset) * MS, c[upto], "o-", ms=3.5, lw=1.1, color=BLUE)
    ax_c.axhline(h, color=INK, lw=1, ls="--")
    ax_c.set_ylabel("CUSUM", color=INK, fontsize=10)
    top = max(h * 1.35, float(np.nanmax(c[upto])) * 1.12)
    ax_c.set_ylim(-0.08 * top, top)
    for ax in (ax_x, ax_c):
        ax.axvline(0, color=INK, lw=1)
        ax.axvline((trig["frame"] - onset) * MS, color=ORANGE, lw=1.6)
        ax.set_xlim(t_lo * MS, t_hi * MS)
    ax_c.set_xlabel("time from the change (ms)", color=INK, fontsize=10)
    info = {"statistic": name, "frames_per_sample": m, "onset": onset, "fire_frame": fire["frame"], "trigger_frame": trig["frame"],
            "trigger_statistic": trig.get("statistic"), "delay_frames": trig["frame"] - onset,
            "delay_ms": (trig["frame"] - onset) * MS, "capture": [cap["start"], cap["end"]],
            "capture_from_change_ms": [(cap["start"] - onset) * MS, (cap["end"] - onset) * MS],
            "capture_frames": cap["end"] - cap["start"] + 1, "onset_estimate": trig.get("onset_estimate"),
            "tuning": {k: tune[k] for k in ("k", "h", "k_down", "h_down", "mu", "sigma", "frame")},
            "baseline": mu, "sigma_band": [lo, hi], "reference_cusum_crosses_at": None if crossed is None else int(crossed),
            "h": h, "axis_top": top}
    return info, cap


def saved_bar(ax, cap, onset, y, height, text=True):
    """The raw frames a capture keeps, as a bar on a CUSUM axis."""
    a, b = (cap["start"] - onset) * MS, (cap["end"] - onset) * MS
    ax.add_patch(__import__("matplotlib").patches.Rectangle((a, y), b - a, height, color=SAVED, lw=0, zorder=1))
    if text:
        ax.text(b + 0.012 * (ax.get_xlim()[1] - ax.get_xlim()[0]), y + height / 2, "raw frames saved", fontsize=9, color=ORANGE,
                va="center", ha="left")


def run_until_typical(D: Data, engine_test, make, onset, name_filter, target, seeds):
    """Several random runs of the same event; keep the one whose detection delay is closest to `target` frames."""
    best = None
    for seed in seeds:
        feat = make(np.random.default_rng(seed))
        d = D.engine(engine_test, feat)
        trig = first_after(d["triggers"], onset)
        if trig is None or (name_filter and not name_filter(trig.get("statistic", ""))):
            continue
        delay = trig["frame"] - onset
        if best is None or abs(delay - target) < abs(best[0] - target):
            best = (delay, seed, feat, d)
    return best


def fig_chip_a(out: Path, engine_test: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = Data("chip_a")
    classes = np.load(D.dir / "classes.npy")
    n, onset, window, scale = 40_000, 20_000, [100.0, 160.0], 1.10
    events = [{"label": "edge_up", "window": window, "scale": scale, "start": onset, "end": onset + 12_000}]
    make = lambda rng: ms.inject_features(D.fx, D.spectra, classes, D.pool, D.feat, events, n, rng)[0]  # noqa: E731
    delay, seed, feat, d = run_until_typical(D, engine_test, make, onset, lambda s: s == "edge", 95, range(1, 9))

    fig = plt.figure(figsize=(12.6, 6.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.45], height_ratios=[1.25, 1], hspace=0.12, wspace=0.2,
                          left=0.065, right=0.985, top=0.86, bottom=0.1)
    ax = fig.add_subplot(gs[:, 0])
    style(ax)
    mean = D.spectra[D.pool].mean(0).astype(np.float64)
    w = 4
    sm = np.convolve(mean, np.ones(w) / w, mode="same") / D.fx.disp
    sel = (D.fx.centers > -40) & (D.fx.centers < 420)
    ax.semilogy(D.fx.centers[sel], sm[sel], color=BLUE, lw=1.3)
    ax.axvspan(window[0], window[1], color=SAVED, lw=0, alpha=0.8)
    ax.set_ylim(0.08, 300)
    ax.set_xlim(-40, 420)
    share = float(D.samples(D.feat, "edge")[0].mean())
    ax.text(130, 9, f"watched window\n100–160 eV:\n{100 * share:.1f} % of the\nelectrons", fontsize=10, color=INK, ha="center",
            va="bottom")
    ax.text(8, 150, "zero loss", fontsize=10, color=MUTED, ha="left")
    ax.set_xlabel("energy loss (eV, provisional scale)", color=INK, fontsize=10)
    ax.set_ylabel("electrons per eV per frame", color=INK, fontsize=10)
    ax.set_title("Measured Chip A spectrum (mean of 1,230 frames)", loc="left", fontsize=11, color=INK)

    ax_x, ax_c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    info, cap = timeline(ax_x, ax_c, D, feat, d, "edge", onset, -640, 448, "%", 100.0, "share of electrons in the window")
    ax_x.tick_params(labelbottom=False)
    ax_x.set_title("Each point: 32 frames (3.5 ms). The window gains 10 % at time 0", loc="left", fontsize=11, color=INK)
    y0, y1 = ax_x.get_ylim()
    ax_x.text(30, info["sigma_band"][0] - 0.03 * (y1 - y0), "learned baseline ± noise", fontsize=9, color=MUTED, ha="center", va="top")
    ax_x.text(-1.0, y0 + 0.04 * (y1 - y0), "change", fontsize=10, color=INK, ha="right", va="bottom")
    tt = info["delay_ms"]
    ax_c.text(tt + 1.0, info["h"] * 0.62, f"trigger\n{info['delay_frames']} frames\n({tt:.0f} ms) later", fontsize=10, color=ORANGE,
              ha="left", va="center")
    ax_c.text(-69, info["h"] * 1.06, "threshold, set from the false-alarm budget", fontsize=9, color=INK, ha="left", va="bottom")
    saved_bar(ax_c, cap, onset, -0.065 * info["axis_top"], 0.05 * info["axis_top"])
    a_ms, b_ms = info["capture_from_change_ms"]
    fig.suptitle(f"A 10 % change in one spectral window (real electrons): caught {tt:.0f} ms later, "
                 f"raw frames kept from {-a_ms:.0f} ms before it",
                 x=0.065, ha="left", fontsize=12.5, color=INK, y=0.955)
    fig.savefig(out / "fig_trigger_example.png", dpi=160)
    plt.close(fig)
    info.update({"dataset": "chip_a", "seed": seed, "event": events[0], "window_share": float(D.samples(D.feat, "edge")[0].mean())})
    return info


def fig_frame(out: Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = Data("chip_a")
    g = D.plan["geometry"]
    capture, k = int(D.m["beam_captures"][0]), 60
    fr = np.load(D.dir / "work" / f"frames_{capture}.npy", mmap_mode="r")[k].astype(np.float32)
    ped = np.fromfile(D.dir / "pedestal.f32", dtype=np.float32).reshape(-1, g["width"])
    hot = np.zeros(ped.shape, dtype=bool)
    hot[32:512] = np.load(D.dir / "work" / "hot.npy")
    v = fr - ped
    v[hot] = 0
    row = next(i for i, r in enumerate(D.frames) if r["capture"] == capture and r["frame_in_burst"] == k + D.frames[0]["frame_in_burst"]
               ) if "frame_in_burst" in D.frames[0] else k
    spec = D.spectra[row].astype(np.float64)
    burst = D.spectra[D.cap == capture].mean(0).astype(np.float64)

    fig = plt.figure(figsize=(12.6, 6.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1, 1.15], hspace=0.38, wspace=0.12,
                          left=0.06, right=0.985, top=0.9, bottom=0.09)
    ax = fig.add_subplot(gs[0, 0])
    by, bx = 2, 8
    img = v[:512].reshape(512 // by, by, g["width"] // bx, bx).max(axis=(1, 3))
    ax.imshow(img, cmap="gray_r", vmin=10, vmax=140, aspect="auto", extent=(0, g["width"], 512, 0), interpolation="nearest")
    zw = g["zlp_width"]
    ax.axvline(zw, color=ORANGE, lw=1)
    ax.axhline(32, color=ORANGE, lw=1)
    box = {"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5}
    ax.text(zw / 2, 500, "zero-loss lane\n(read 4 times)", fontsize=9, color=ORANGE, ha="center", va="bottom", bbox=box)
    ax.text(zw + 40, 500, "core-loss columns", fontsize=9, color=ORANGE, ha="left", va="bottom", bbox=box)
    ax.text(g["width"] - 30, 44, "rows 2–31 above this line: baseline reference", fontsize=9, color=ORANGE, ha="right", va="top", bbox=box)
    x0, y0, wx, wy = zw + 96, 200, 256, 128
    ax.add_patch(matplotlib.patches.Rectangle((x0, y0), wx, wy, fill=False, ec=BLUE, lw=1.4))
    ax.set_xlabel("detector column (physical order)", color=INK, fontsize=10)
    ax.set_ylabel("detector row", color=INK, fontsize=10)
    ax.tick_params(colors=INK, labelsize=10)
    ax.set_title("One raw frame, top detector half, pedestal subtracted (109 µs)", loc="left", fontsize=11, color=INK)

    ax = fig.add_subplot(gs[0, 1])
    ax.imshow(v[y0:y0 + wy, x0:x0 + wx], cmap="gray_r", vmin=10, vmax=140, aspect="auto", interpolation="nearest",
              extent=(x0, x0 + wx, y0 + wy, y0))
    for side in ax.spines.values():
        side.set_color(BLUE)
        side.set_linewidth(1.4)
    ax.tick_params(colors=INK, labelsize=10)
    ax.set_title("Blue box: single electrons", loc="left", fontsize=11, color=INK)

    ax = fig.add_subplot(gs[1, :])
    style(ax)
    w = 8
    nb = len(spec) // w
    e = D.fx.centers[:nb * w].reshape(nb, w).mean(1)
    one = spec[:nb * w].reshape(nb, w).sum(1) / (w * D.fx.disp)
    mean = burst[:nb * w].reshape(nb, w).sum(1) / (w * D.fx.disp)
    sel = (e > -40) & (e < 700)
    floor = 2e-3
    ax.semilogy(e[sel], np.maximum(mean[sel], floor), color=MUTED, lw=1.4, label="mean of the burst (123 frames)")
    ax.semilogy(e[sel], np.maximum(one[sel], floor), ".", ms=5, color=BLUE, label="this frame")
    top = 400
    ax.set_ylim(floor * 1.5, top)
    ax.set_xlim(-40, 700)
    y = top
    for st in D.plan["statistics"]:
        info = st.get("info", {})
        if info.get("kind") not in ("fraction", "ratio", "centroid") or st["name"] == "tail":
            continue
        y /= 2.4
        wdw = info["window_eV"]
        ax.plot(wdw, [y, y], color=INK, lw=2.2, solid_capstyle="butt")
        ax.text(wdw[1] + 6, y, st["name"], fontsize=9, color=INK, va="center")
    ax.axvspan(200, 700, color=GRID, alpha=0.5, lw=0)
    ax.text(690, floor * 2.2, "scan: 100 eV bins every 50 eV, from 200 to 2,400 eV", fontsize=9, color=MUTED, ha="right")
    ax.text(410, 2.0, "tail: 400 to 2,400 eV", fontsize=9, color=INK, ha="left", va="center")
    ax.plot([400, 700], [1.2, 1.2], color=INK, lw=2.2, solid_capstyle="butt")
    ax.set_xlabel("energy loss (eV, provisional scale)", color=INK, fontsize=10)
    ax.set_ylabel("electrons per eV per frame", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=10, loc="upper right", bbox_to_anchor=(1.0, 0.98))
    ax.set_title(f"The same frame reduced to a spectrum ({spec.sum():,.0f} electrons), and the windows the menu watches",
                 loc="left", fontsize=11, color=INK)
    fig.savefig(out / "fig_what_it_sees.png", dpi=160)
    plt.close(fig)
    return {"dataset": "chip_a", "capture": capture, "frame_in_file": k, "spectra_row": int(row), "electrons": float(spec.sum()),
            "lane_electrons": float(spec[:192].sum()), "core_electrons": float(spec[192:].sum())}


def fig_lmto(out: Path, engine_test: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = Data("lmto")
    classes = np.load(D.dir / "classes.npy")
    res = {}
    fig = plt.figure(figsize=(12.6, 6.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.12, wspace=0.22, left=0.065, right=0.985, top=0.84, bottom=0.1)

    # a real change: frames of captures 1-4 after frames of captures 5-10
    n, onset = 40_000, 20_000
    other = np.nonzero(np.isin(D.cap, D.m["switch_captures"]))[0]
    rng = np.random.default_rng(3)
    feat = D.feat[rng.integers(0, len(D.feat), size=n)]
    feat[onset:] = D.feat_all[other][rng.integers(0, len(other), size=n - onset)]
    d = D.engine(engine_test, feat)
    ax_x, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    info, cap = timeline(ax_x, ax_c, D, feat, d, "zlp_pos", onset, -384, 336, "eV", 1.0, "zero-loss position")
    ax_x.tick_params(labelbottom=False)
    ax_x.set_title("A real change between bursts: the zero-loss peak moves 0.7 eV\n16 frames (1.7 ms) per point", loc="left",
                   fontsize=11, color=INK)
    ax_c.text(info["delay_ms"] + 0.8, info["h"] * 0.6, f"trigger\n{info['delay_frames']} frames\n({info['delay_ms']:.1f} ms) later",
              fontsize=10, color=ORANGE, ha="left", va="center")
    saved_bar(ax_c, cap, onset, -0.065 * info["axis_top"], 0.05 * info["axis_top"])
    res["switch"] = info

    # a weak change, found by the scan
    n, onset, window, scale = 70_000, 30_000, [250.0, 300.0], 1.25
    events = [{"label": "loss_up", "window": window, "scale": scale, "start": onset, "end": n}]
    make = lambda rng: ms.inject_features(D.fx, D.spectra, classes, D.pool, D.feat, events, n, rng)[0]  # noqa: E731
    delay, seed, feat, d = run_until_typical(D, engine_test, make, onset, lambda s: s.startswith("loss_"), 1823, range(1, 13))
    trig = first_after(d["triggers"], onset)
    ax_x, ax_c = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    info, cap = timeline(ax_x, ax_c, D, feat, d, trig["statistic"], onset, -3072, 3328, "%", 100.0, "share of electrons in the bin")
    ax_x.tick_params(labelbottom=False)
    wdw = D.plan["statistics"][D.names.index(trig["statistic"])]["info"]["window_eV"]
    ax_x.set_title(f"A weak change found by the scan: +25 % at 250–300 eV\n"
                   f"bin {wdw[0]:.0f}–{wdw[1]:.0f} eV, 128 frames (14 ms) per point", loc="left", fontsize=11, color=INK)
    ax_c.text(info["delay_ms"] + 8, info["h"] * 0.6, f"trigger\n{info['delay_frames']:,} frames\n({info['delay_ms']:.0f} ms) later",
              fontsize=10, color=ORANGE, ha="left", va="center")
    saved_bar(ax_c, cap, onset, -0.065 * info["axis_top"], 0.05 * info["axis_top"], text=False)
    back = info["trigger_frame"] - cap["start"]
    ax_c.text(-325, info["h"] * 0.42, f"raw frames saved:\n{back:,} before the trigger,\nmore than the 896-frame\nring used so far", fontsize=9,
              color=ORANGE, va="center", ha="left")
    info.update({"seed": seed, "event": events[0], "bin_eV": wdw, "frames_before_trigger": int(back)})
    res["scan"] = info
    fig.suptitle("LMTO, 180 electrons per frame: a strong change is caught in 2 ms; a weak one takes 0.2 s "
                 "and needs a deeper ring", x=0.065, ha="left", fontsize=13, color=INK, y=0.965)
    fig.savefig(out / "fig_lmto_examples.png", dpi=160)
    plt.close(fig)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="frame,chip_a,lmto")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "examples.json"
    S = json.loads(path.read_text()) if path.exists() else {}
    only = set(a.only.split(","))
    if "frame" in only:
        S["frame"] = fig_frame(out)
    if "chip_a" in only:
        S["chip_a_edge"] = fig_chip_a(out, a.engine_test)
    if "lmto" in only:
        S["lmto"] = fig_lmto(out, a.engine_test)
    path.write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
