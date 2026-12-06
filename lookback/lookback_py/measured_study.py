"""The trigger menu on measured bursts: real noise, false alarms, and changes made of real electrons.

    python -I lookback_py/measured_study.py --config configs/measured_chip_a.json --data data/measured/chip_a
            --menu configs/menus/measured_chip_a.json --out results/measured/chip_a --engine-test cpp/engine_test
            [--steps noise,quiet,inject,switch] [--frames 2000000] [--budgets 1e4,3e4,1e5,3e5]

DATA is measured_prep.py's output: one spectrum per measured frame (the recorder's reduction), and the same
frame split into random row classes. A burst is 123 consecutive frames, far fewer than the trigger needs to
learn a baseline, so long runs are assembled from the measured frames:

  plan    the menu is expanded against the mean measured spectrum (rx_model.expand_menu), which also gives
          the Poisson-only prediction of every statistic's noise (rx_model.predict)
  noise   per statistic: measured noise of an m-frame sample against that prediction; how much consecutive
          frames are correlated; how far the bursts differ from each other
  quiet   false alarms against the budget on long sequences without a change, replayed by the host engine
          (cpp/engine_test) at several budgets:
            poisson   Poisson counts around the mean measured spectrum (the model's assumption; control)
            shuffled  measured frames drawn at random: the real distribution of a frame, no time structure
            motion    shuffled, with the 60 Hz motion of the zero loss (fitted per burst) put back as one
                      coherent sinusoid in run time: the one strong frame-to-frame correlation in the data
          (Whole bursts in their measured order cannot be used: 6 to 10 distinct bursts cannot produce the
          rare runs a false alarm is made of.)
  inject  changes made of real electrons: inside an event, a window of the spectrum gains the electrons of
          k of the row classes of another measured frame (+5 % per class), or loses k of its own classes
  switch  (config measured.switch_captures) the run alternates between two groups of bursts taken under
          different conditions: a change that really happened between two bursts

Writes OUT/plan/, summary.json, summary.md and figures.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lookback_py import menu_eval  # noqa: E402
from lookback_py.model import load_config  # noqa: E402
from lookback_py.plan import build_plan, write_plan_txt  # noqa: E402
from lookback_py.reduce_ref import Reducer  # noqa: E402
from lookback_py.rx_calibrate import poisson_interval  # noqa: E402
from lookback_py.rx_menu_calibrate import scaled_plan_text  # noqa: E402
from lookback_py.rx_model import expand_menu, predict  # noqa: E402
from lookback_py.trigger_ref import cusum_arl, stat_params  # noqa: E402

FRAME_S = 109.227e-6


# ------------------------------------------------------------------------------------------------ features
class Features:
    """The plan's features (window sums, scan bins) of stitched spectra, from two cumulative sums.

    A window sum with fractional column weights is the integral of the spectrum, taken as constant inside
    each column, between the window's edges; that is what reduce_ref.Reducer computes column by column
    (checked against it in main). Aligned windows move with the frame's ZLP offset delta.
    """

    def __init__(self, plan: dict):
        sp = plan["spectrum"]
        self.disp, self.zlp_col, self.n = float(sp["dispersion_eV"]), float(sp["zlp_column"]), int(sp["columns"])
        self.centers = (np.arange(self.n, dtype=np.float64) - self.zlp_col) * self.disp
        self.items = [(p["window_eV"], p.get("weight", "flat") == "energy", bool(p.get("align", True)))
                      for p in plan["projections"]]
        for ft in plan.get("features", []):
            if ft["type"] != "bin":
                raise SystemExit("measured_study: template features need model scenes; use windows and scans")
            self.items.append((ft["window_eV"], False, True))
        self.k = len(plan["projections"])
        a = plan["alignment"]
        self.a_num, self.a_den = int(a["num_index"]), int(a["den_index"])
        self.min_den = float(plan["cusum"]["min_denominator"])

    @staticmethod
    def _integral(c: np.ndarray, s: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Integral of the piecewise-constant spectrum from column edge 0 to position u (in columns)."""
        n = s.shape[1]
        u = np.clip(u, 0.0, n)
        j = np.minimum(u.astype(np.int64), n - 1)
        r = np.arange(len(u))
        return c[r, j] + (u - j) * s[r, j]

    def __call__(self, spectra: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = spectra.astype(np.float64)
        f = len(s)
        zero = np.zeros((f, 1))
        c0 = np.concatenate([zero, np.cumsum(s, axis=1)], axis=1)
        c1 = np.concatenate([zero, np.cumsum(s * self.centers[None], axis=1)], axis=1)
        out = np.zeros((f, len(self.items)))

        def window(i, delta):
            (lo, hi), energy, _ = self.items[i]
            ulo = (lo + delta) / self.disp + self.zlp_col + 0.5
            uhi = (hi + delta) / self.disp + self.zlp_col + 0.5
            v = self._integral(c0, s, uhi) - self._integral(c0, s, ulo)
            if energy:  # sum of overlap * (E_s - delta)
                # the fractional edge columns carry their own centre energy, as in the reference
                e = self._integral_e(c1, s, uhi) - self._integral_e(c1, s, ulo)
                return e - delta * v
            return v

        zeros = np.zeros(f)
        for i, (_w, _e, align) in enumerate(self.items):
            if not align:
                out[:, i] = window(i, zeros)
        den = out[:, self.a_den]
        delta = np.where(den >= self.min_den, out[:, self.a_num] / np.where(den == 0, 1.0, den), 0.0)
        for i, (_w, _e, align) in enumerate(self.items):
            if align:
                out[:, i] = window(i, delta)
        return out, delta

    def _integral_e(self, c1: np.ndarray, s: np.ndarray, u: np.ndarray) -> np.ndarray:
        n = s.shape[1]
        u = np.clip(u, 0.0, n)
        j = np.minimum(u.astype(np.int64), n - 1)
        r = np.arange(len(u))
        return c1[r, j] + (u - j) * s[r, j] * self.centers[j]


# ------------------------------------------------------------------------------------------------ plan
def make_plan(cfg: dict, menu: dict, mean_spec: np.ndarray, prep_plan: dict, out: Path):
    disp = float(cfg["spectrometer"]["dispersion_eV_per_column"])
    centers = (np.arange(len(mean_spec), dtype=np.float64) - float(cfg["spectrometer"]["zlp_stitched_column"])) * disp
    cfg2, templates = expand_menu(cfg, menu, mean_spec[None], centers, disp)
    plan = build_plan(cfg2)
    for key in ("adu_per_electron_core", "adu_per_electron_zlp"):
        plan["reduction"][key] = prep_plan["reduction"][key]
    for st in plan["statistics"]:
        if st.get("above_rel") is not None or st.get("below_rel") is not None:
            raise SystemExit("measured_study: give levels as absolute values (above, below)")
    pred = predict(plan, mean_spec[None].astype(np.float64), ["baseline"], templates)
    (out / "plan").mkdir(parents=True, exist_ok=True)
    (out / "plan" / "plan.json").write_text(json.dumps(plan, indent=1))
    write_plan_txt(plan, out / "plan" / "plan.txt")
    return plan, pred


AUX_DIR: Path | None = None   # measured_prep's plan directory: pedestal.f32 and row_weight.f32, which Plan::load reads


def run_engine(engine_test: str, plan_dir: Path, feat: np.ndarray, work: Path, plan_text: str | None = None) -> dict:
    """The host engine (cpp/engine_test) on a feature array; plan_text replaces plan.txt (other budgets)."""
    fpath = work / "features.f64"
    if feat is not None:
        feat.tofile(fpath)
    pdir = work / "plan_run"
    pdir.mkdir(exist_ok=True)
    (pdir / "plan.txt").write_text(plan_text if plan_text is not None else (plan_dir / "plan.txt").read_text())
    for name in ("pedestal.f32", "row_weight.f32"):
        if not (pdir / name).exists():
            (pdir / name).symlink_to((AUX_DIR / name).resolve())
    res = work / "engine.json"
    subprocess.run([engine_test, str(pdir), str(fpath), str(res)], check=True, stdout=subprocess.DEVNULL)
    return json.loads(res.read_text())


def groups_of(plan: dict) -> dict:
    out = {}
    for st in plan["statistics"]:
        kind = st.get("info", {}).get("kind", "")
        out[st["name"]] = "scan" if kind == "scan" else ("instrument" if st["class"] == "instrument" else "named")
    return out


# ------------------------------------------------------------------------------------------------ noise
def transform(x: np.ndarray, power: float) -> np.ndarray:
    return np.log(np.abs(x)) if power == 0.0 else np.abs(x) ** power if power != 1.0 else x


def noise_table(plan: dict, pred: list[dict], feat: np.ndarray, cap: np.ndarray, rng,
                counted: tuple[np.ndarray, list[dict]] | None = None) -> list[dict]:
    """counted: (features of the counted spectra, their Poisson prediction), for the comparison columns."""
    params = stat_params(plan)
    rows = []
    bursts = [np.nonzero(cap == c)[0] for c in np.unique(cap)]
    n_blocks = sum(len(ii) // 16 for ii in bursts)
    for i_stat, (st, p, e) in enumerate(zip(plan["statistics"], params, pred)):
        a, b = feat[:, p.num], feat[:, p.den]
        # m-frame samples of frames drawn at random
        idx = rng.integers(0, len(a), size=(20000, p.m))
        x = a[idx].sum(1) / b[idx].sum(1)
        sd = float(x.std())
        y = transform(x, p.power)
        skew = float(((y - y.mean()) ** 3).mean() / y.std() ** 3)
        # consecutive frames inside a burst: variance of 16-frame sums against 16 single frames, on the
        # linearised statistic r = a - x0 b (its sums are what the ratio of sums fluctuates with)
        x0 = a.mean() / b.mean()
        r = a - x0 * b
        v1, v16, lag1_n, lag1_d = [], [], 0.0, 0.0
        for ii in bursts:
            rr = r[ii] - r[ii].mean()
            v1.append(rr.var())
            nb = len(rr) // 16
            blk = rr[:nb * 16].reshape(nb, 16).sum(1)
            v16.append(blk.var() * nb / (nb - 1) if nb > 1 else np.nan)
            lag1_n += float((rr[1:] * rr[:-1]).sum())
            lag1_d += float((rr * rr).sum())
        corr16 = float(np.nanmean(v16) / (16.0 * np.mean(v1) * (1 - 16 / 123.0)))   # mean removal per burst costs 16/123
        # burst means against what the within-burst noise allows
        means = np.array([a[ii].sum() / b[ii].sum() for ii in bursts])
        sd_frame = math.sqrt(float(np.mean(v1))) / b.mean()
        expect = sd_frame / math.sqrt(np.mean([len(ii) for ii in bursts]))
        counts = float((b if e["kind"] == "centroid" else a).mean() * p.m)
        rows.append({"statistic": st["name"], "kind": e["kind"], "frames_per_sample": p.m,
                     "counts_per_sample": counts, "value": float(x.mean()),
                     "sigma_poisson": e["sigma_per_sample"], "sigma_measured": sd,
                     "ratio": sd / e["sigma_per_sample"], "skew_transformed": skew,
                     "lag1_correlation": lag1_n / lag1_d if lag1_d else 0.0, "variance_ratio_16_frames": corr16,
                     "variance_ratio_16_frames_error": math.sqrt(2.0 / max(1, n_blocks - len(bursts))),
                     "burst_means": means.tolist(), "burst_sd": float(means.std(ddof=1)),
                     "burst_sd_over_expected": float(means.std(ddof=1) / expect),
                     "burst_sd_in_sample_sigmas": float(means.std(ddof=1) / sd),
                     "change": e.get("change"), "change_abs": e.get("change_abs", False),
                     "window_eV": st.get("info", {}).get("window_eV")})
        if counted is not None:
            cf, cpred = counted
            xc = cf[:, p.num][idx].sum(1) / cf[:, p.den][idx].sum(1)
            rows[-1].update({"counted_sigma": float(xc.std()), "counted_value": float(xc.mean()),
                             "counted_sigma_poisson": cpred[i_stat]["sigma_per_sample"],
                             "counted_ratio": float(xc.std() / cpred[i_stat]["sigma_per_sample"]),
                             "counted_relative_to_sum": float((xc.std() / abs(xc.mean())) / (sd / abs(x.mean())))
                             if e["kind"] != "centroid" else float(xc.std() / sd)})
    return rows


# ------------------------------------------------------------------------------------------------ sequences
def zlp_motion(feat: np.ndarray, cap: np.ndarray, frame_in_burst: np.ndarray, fx: Features, cycles_per_frame: float) -> dict:
    """Per burst, a sinusoid at the mains frequency fitted to the per-frame ZLP position (eV).

    Returns the fit per burst, the mean amplitude, and every frame's position with its burst's fit removed
    (residual + the common mean)."""
    pos = feat[:, fx.a_num] / np.where(feat[:, fx.a_den] > 0, feat[:, fx.a_den], 1.0)
    w = 2.0 * np.pi * cycles_per_frame
    resid = np.zeros(len(pos))
    fits = []
    for c in np.unique(cap):
        ii = np.nonzero(cap == c)[0]
        t = frame_in_burst[ii].astype(np.float64)
        A = np.stack([np.ones_like(t), np.sin(w * t), np.cos(w * t)], axis=1)
        coef, *_ = np.linalg.lstsq(A, pos[ii], rcond=None)
        resid[ii] = pos[ii] - A @ coef
        fits.append({"capture": int(c), "mean_eV": float(coef[0]), "amplitude_eV": float(np.hypot(coef[1], coef[2])),
                     "residual_sd_eV": float(resid[ii].std())})
    amp = float(np.sqrt(np.mean([f["amplitude_eV"] ** 2 for f in fits])))
    return {"fits": fits, "amplitude_eV": amp, "cycles_per_frame": cycles_per_frame,
            "position_sd_eV": float(pos.std()), "residual_sd_eV": float(resid.std()),
            "residual_position": resid + float(np.mean([f["mean_eV"] for f in fits]))}


def motion_features(feat: np.ndarray, motion: dict, fx: Features, n: int, rng) -> np.ndarray:
    """Measured frames drawn at random, with the fitted ZLP motion put back as one coherent sinusoid in run
    time: each frame's position is its residual plus amplitude * sin(2 pi f t). Only the energy-weighted ZLP
    sum changes; the aligned windows keep the offset each frame was measured with."""
    idx = rng.integers(0, len(feat), size=n)
    out = feat[idx]
    t = np.arange(n, dtype=np.float64)
    pos = motion["residual_position"][idx] + motion["amplitude_eV"] * np.sin(2.0 * np.pi * motion["cycles_per_frame"] * t)
    out[:, fx.a_num] = pos * out[:, fx.a_den]
    return out


def poisson_features(fx: Features, mean_spec: np.ndarray, n: int, rng, chunk: int = 8192) -> np.ndarray:
    out = np.empty((n, len(fx.items)))
    lam = np.clip(mean_spec.astype(np.float64), 0.0, None)
    for s in range(0, n, chunk):
        k = min(chunk, n - s)
        out[s:s + k] = fx(rng.poisson(lam, size=(k, len(lam))).astype(np.float32))[0]
    return out


def false_alarms(engine_test: str, plan: dict, plan_dir: Path, feat: np.ndarray, budgets: list[float], work: Path) -> dict:
    text = (plan_dir / "plan.txt").read_text()
    groups = groups_of(plan)
    frames = len(feat)
    feat.tofile(work / "features.f64")
    rows = []
    for budget in budgets:
        new_text, _base = scaled_plan_text(text, budget)
        d = run_engine(engine_test, plan_dir, None, work, new_text)
        count = {g: {"up": 0, "down": 0} for g in ("named", "scan", "instrument")}
        per_stat: dict = {}
        other: dict = {}
        for s in d["signals"]:
            g = groups[s["statistic"]]
            if s["rule"] != "cusum":
                other[s["rule"]] = other.get(s["rule"], 0) + 1
                continue
            way = "up" if s["direction"] > 0 else "down"
            count[g][way] += 1
            if g != "scan":
                per_stat.setdefault(s["statistic"], {"up": 0, "down": 0})[way] += 1
        expected = frames / budget
        lo, hi = poisson_interval(expected)
        n_shared = sum(1 for g in groups.values() if g in ("named", "instrument"))
        row = {"budget_frames": budget, "expected_per_group": expected, "expected_95": [lo, hi],
               "other_rule_fires": other, "per_statistic": per_stat}
        for g in ("named", "scan", "instrument"):
            if g in groups.values():
                nfire = count[g]["up"] + count[g]["down"]
                share = sum(1 for v in groups.values() if v == g) / n_shared if g != "scan" else 1.0
                row[g] = {**count[g], "fires": nfire, "expected": expected * share,
                          "ratio": nfire / (expected * share) if expected * share > 0 else None}
        rows.append(row)
    return {"frames": frames, "budgets": rows}


# ------------------------------------------------------------------------------------------------ injection
def inject_features(fx: Features, spectra: np.ndarray, classes: np.ndarray, pool: np.ndarray, pool_feat: np.ndarray,
                    events: list[dict], n: int, rng, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Features of a run of n frames drawn at random from `pool` (indices into spectra), with events."""
    n_cls = classes.shape[1]
    idx = pool[rng.integers(0, len(pool), size=n)]
    where = {int(p): i for i, p in enumerate(pool)}
    feat = pool_feat[[where[int(i)] for i in idx]] if len(pool) < len(spectra) else pool_feat[idx]
    for e in events:
        lo, hi = e["window"]
        cols = np.nonzero((fx.centers >= lo) & (fx.centers < hi))[0]
        c0, c1 = int(cols[0]), int(cols[-1]) + 1
        k = int(round(abs(e["scale"] - 1.0) * n_cls))
        if k == 0:
            continue
        for s in range(e["start"], min(e["end"], n), chunk):
            t = np.arange(s, min(s + chunk, e["end"], n))
            spec = spectra[idx[t]].copy()
            pick = np.argsort(rng.random((len(t), n_cls)), axis=1)[:, :k]          # k random classes per frame
            if e["scale"] > 1.0:
                donor = pool[rng.integers(0, len(pool), size=len(t))]
                spec[:, c0:c1] += classes[donor[:, None], pick, c0:c1].sum(axis=1)
            else:
                spec[:, c0:c1] -= classes[idx[t][:, None], pick, c0:c1].sum(axis=1)
            feat[t] = fx(spec)[0]
    return feat, idx


def stat_value(plan: dict, vec: np.ndarray) -> np.ndarray:
    return np.array([vec[st["num_index"]] / vec[st["den_index"]] for st in plan["statistics"]])


def expected_delays(plan: dict, tunings: list[dict], x0: np.ndarray, x1: np.ndarray) -> dict:
    """Per statistic: the delay its CUSUM should need for the change x0 -> x1, from its own last tuning."""
    params = stat_params(plan)
    last = {}
    for t in tunings:
        last.setdefault(t["statistic"], t)          # the first tuning: learned on quiet frames
    out = {}
    for i, (st, p) in enumerate(zip(plan["statistics"], params)):
        t = last.get(st["name"])
        if t is None or p.change <= 0:
            continue
        y0, y1 = transform(np.array([x0[i]]), p.power)[0], transform(np.array([x1[i]]), p.power)[0]
        d = (y1 - y0) / t["sigma"]
        k, h = (t["k"], t["h"]) if d > 0 else (t["k_down"], t["h_down"])
        armed = (p.flags & 1) if d > 0 else (p.flags & 2)
        out[st["name"]] = {"shift_sigma": float(d), "relative_change": float(x1[i] / x0[i] - 1.0),
                           "delay_frames": float(cusum_arl(k, h, abs(d)) * p.m) if armed and abs(d) > k else None}
    return out


def summarize_events(rows: list[dict], points: list[dict], expect: dict, captures: list[dict]) -> list[dict]:
    """Per event label and edge: how often and how fast it was caught, by what, and what its capture holds."""
    out = {}
    for r, c in zip(rows, points):
        key = (c["event"]["label"].split("#")[0], r["edge"])
        o = out.setdefault(key, {"label": key[0], "edge": key[1], "window_eV": c["event"]["window"], "scale": c["event"]["scale"],
                                 "n": 0, "caught": 0, "first": {}, "delays": [], "holds_change": 0, "depth": []})
        o["n"] += 1
        fires = [(s["delay_frames"], s["statistic"]) for s in r["signals"] if s["rule"] in ("cusum", "fast", "drift", "level")]
        if r["scan"]:
            fires.append((r["scan"]["first_delay_frames"], "scan"))
        real = [t for t in r["triggers"] if t["rule"] != "periodic"]
        if fires and real:
            d, who = min(fires)
            o["caught"] += 1
            o["delays"].append(d)
            o["first"][who] = o["first"].get(who, 0) + 1
        if real:   # the capture of the first trigger: does it reach back to the change, and how deep is it
            tf = c["frame"] + min(t["delay_frames"] for t in real)
            inside = [cp for cp in captures if cp["start"] <= tf <= cp["end"]]
            if inside:
                o["depth"].append(tf - inside[0]["start"])
                o["holds_change"] += int(inside[0]["start"] <= c["frame"])
    res = []
    for (label, edge), o in out.items():
        e = expect[(label, edge)]
        best = [(v["delay_frames"], k) for k, v in e.items() if v["delay_frames"] is not None]
        o["predicted"] = {"statistic": min(best)[1], "delay_frames": min(best)[0]} if best else None
        o["median_delay_frames"] = float(np.median(o["delays"])) if o["delays"] else None
        o["delay_range_frames"] = [int(min(o["delays"])), int(max(o["delays"]))] if o["delays"] else None
        o["median_depth_frames"] = float(np.median(o["depth"])) if o["depth"] else None
        o["max_depth_frames"] = int(max(o["depth"])) if o["depth"] else None
        o["expected_by_statistic"] = {k: v for k, v in e.items() if v["delay_frames"] is not None}
        res.append(o)
    return res


# ------------------------------------------------------------------------------------------------ figures
INK, MUTED, GRID = "#1f2933", "#7b8794", "#d9dee4"
BLUE, ORANGE, GREEN, PURPLE = "#2f6fb7", "#d9822b", "#3a8f5c", "#7a5ab8"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_spectrum(path: Path, fx: Features, groups: dict, plan: dict, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.2))
    style(ax)
    width = max(1, int(round(2.0 / fx.disp))) if fx.disp < 0.5 else 1
    colors = (BLUE, ORANGE, GREEN, PURPLE)
    for (label, spec), col in zip(groups.items(), colors):
        s = np.convolve(spec, np.ones(width) / width, mode="same") / fx.disp
        ax.semilogy(fx.centers, s, lw=1.2, color=col, label=label)
    top = ax.get_ylim()[1]
    bottom = max(ax.get_ylim()[0], top * 1e-5)             # empty columns would stretch the axis down
    ax.set_ylim(bottom, top)
    named = [st for st in plan["statistics"] if st.get("info", {}).get("kind") in ("fraction", "ratio", "centroid")]
    y = top
    for st in named:
        w = st["info"].get("window_eV")
        if not w:
            continue
        y /= 2.6
        ax.plot(w, [y, y], color=INK, lw=2, solid_capstyle="butt")
        ax.text(w[1], y, "  " + st["name"], va="center", fontsize=8, color=INK,
                bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 0.6})
    scan = [st["info"]["window_eV"] for st in plan["statistics"] if st.get("info", {}).get("kind") == "scan"]
    if scan:
        lo, hi = min(w[0] for w in scan), max(w[1] for w in scan)
        ax.axvspan(lo, hi, color=GRID, alpha=0.45, lw=0)
        ax.text(lo, bottom * 1.6, f"  shaded: {len(scan)} scan bins", ha="left", fontsize=8, color=MUTED)
    ax.set_xlim(fx.centers[0], fx.centers[-1])
    ax.set_xlabel("energy loss (eV, provisional scale)", color=INK)
    ax.set_ylabel("electrons per eV per frame", color=INK)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_noise(path: Path, noise: list[dict], title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    named = [r for r in noise if r["kind"] != "scan"]
    scan = [r for r in noise if r["kind"] == "scan"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axs[0]
    style(ax)
    yy = np.arange(len(named))[::-1]
    ax.barh(yy, [r["ratio"] for r in named], height=0.55, color=BLUE)
    for y, r in zip(yy, named):
        ax.text(r["ratio"] + 0.03, y, f"{r['ratio']:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(1.0, color=INK, lw=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([r["statistic"] for r in named])
    ax.set_xlim(0, max(1.6, max(r["ratio"] for r in named) * 1.2))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("measured noise / Poisson prediction", color=INK)
    ax.set_title("Named statistics", loc="left", fontsize=10, color=INK)
    ax = axs[1]
    style(ax)
    if scan:
        e = [0.5 * (r["window_eV"][0] + r["window_eV"][1]) for r in scan]
        ax.plot(e, [r["ratio"] for r in scan], "o-", ms=4, lw=1.2, color=BLUE)
        ax.axhline(1.0, color=INK, lw=1)
        ax.set_ylim(0.8, max(1.6, max(r["ratio"] for r in scan) * 1.1))
        ax.set_xlabel("scan bin centre (eV)", color=INK)
        ax.set_ylabel("measured / Poisson", color=INK)
        ax.set_title("Scan bins", loc="left", fontsize=10, color=INK)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def fig_false_alarms(path: Path, quiet: dict, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    modes = [m for m in ("poisson", "shuffled", "motion") if m in quiet]
    labels = {"poisson": "Poisson model", "shuffled": "measured frames, shuffled", "motion": "shuffled, 60 Hz motion coherent"}
    colors = {"poisson": MUTED, "shuffled": BLUE, "motion": ORANGE}
    grp = [g for g in ("named", "scan", "instrument") if g in quiet[modes[0]]["budgets"][0]]
    names = {"named": "Named statistics", "scan": "Scan", "instrument": "Zero-loss position"}
    fig, axs = plt.subplots(1, len(grp), figsize=(3.8 * len(grp), 3.8), squeeze=False)
    for ax, g in zip(axs[0], grp):
        style(ax)
        for m in modes:
            rows = quiet[m]["budgets"]
            x = [r["budget_frames"] for r in rows]
            y = [max(r[g]["fires"], 0.3) for r in rows]
            ax.loglog(x, y, "o-", ms=5, lw=1.4, color=colors[m], label=labels[m])
        rows = quiet[modes[0]]["budgets"]
        ax.loglog([r["budget_frames"] for r in rows], [r[g]["expected"] for r in rows], "--", color=INK, lw=1, label="budget")
        if any(r[g]["fires"] == 0 for m in modes for r in quiet[m]["budgets"]):
            ax.text(rows[0]["budget_frames"], 0.36, "no fires", fontsize=8, color=MUTED, va="bottom")
        ax.set_title(names[g], loc="left", fontsize=10, color=INK)
        ax.set_xlabel("budget (frames per false alarm)", color=INK)
    axs[0][0].set_ylabel(f"fires in {quiet[modes[0]]['frames']:,} quiet frames", color=INK)
    axs[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ report
def ms(frames: float) -> str:
    return f"{frames * FRAME_S * 1e3:.0f}"


def write_summary(out: Path, S: dict, title: str):
    L = [f"# {title}", ""]
    p = S["prep"]
    L += [f"- {p['frames']} measured frames from {len(p['captures'])} bursts (top detector half): "
          f"{p['electrons_per_frame']['lane']:.0f} electrons per frame in the ZLP lane and {p['electrons_per_frame']['core']:.0f} in the core-loss columns.",
          f"- Per frame, {p['restored_per_frame']:.0f} samples had a JESD alignment character undone; {p['hot_pixels']} hot pixels masked; "
          f"X-ray veto in {p['frames_with_xray_veto']} frames.",
          f"- Quiet pool: {S['pool']['frames']} frames of captures {S['pool']['captures']}; menu `{S['menu']}`: "
          f"{S['statistics']['named'] + S['statistics'].get('instrument', 0)} named statistics and {S['statistics'].get('scan', 0)} scan bins.", ""]
    if "lane" in S:
        a = S["lane"]
        L += ["## The lane as an analog sum (the reduction as built)", "",
              "| | lane sum per frame (electrons) | its noise per frame | Poisson expectation |", "|---|---|---|---|",
              f"| analog sum of all lane pixels | {a['analog_mean']:.0f} | {a['analog_sd']:.0f} | {a['analog_poisson']:.0f} |",
              f"| lane pixels above {a['threshold_adu']:g} ADU | {a['threshold_mean']:.0f} | {a['threshold_sd']:.0f} | {a['threshold_poisson']:.0f} |", ""]
    L += ["## Noise of each statistic against the Poisson prediction", "",
          "| statistic | kind | frames per sample | counts per sample | Poisson sigma | measured sigma | ratio | if counted: ratio to Poisson | if counted: sigma against the sum | 16-frame variance ratio | burst-to-burst scatter / expected |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in S["noise"]:
        if r["kind"] == "scan":
            continue
        unit = (lambda v: f"{v:.3g} eV") if r["kind"] == "centroid" else (lambda v, x=r["value"]: f"{100 * v / abs(x):.2f} %")
        cnt = f"{r['counts_per_sample']:.0f}" if r["counts_per_sample"] else ""
        L.append(f"| {r['statistic']} | {r['kind']} | {r['frames_per_sample']} | {cnt} | {unit(r['sigma_poisson'])} | "
                 f"{unit(r['sigma_measured'])} | {r['ratio']:.2f} | "
                 + (f"{r['counted_ratio']:.2f} | {r['counted_relative_to_sum']:.2f} | " if "counted_ratio" in r else " | | ")
                 + f"{r['variance_ratio_16_frames']:.2f} ± {r['variance_ratio_16_frames_error']:.2f} | {r['burst_sd_over_expected']:.1f} |")
    scan = [r for r in S["noise"] if r["kind"] == "scan"]
    if scan:
        rr = [r["ratio"] for r in scan]
        L += ["", f"Scan ({len(scan)} bins, {scan[0]['frames_per_sample']}-frame samples, {min(r['counts_per_sample'] for r in scan):.0f} to "
              f"{max(r['counts_per_sample'] for r in scan):.0f} counts per sample): measured / Poisson {min(rr):.2f} to {max(rr):.2f}, "
              f"median {np.median(rr):.2f}; burst-to-burst scatter / expected median "
              f"{np.median([r['burst_sd_over_expected'] for r in scan]):.1f}, largest {max(r['burst_sd_over_expected'] for r in scan):.1f}."]
        if "counted_ratio" in scan[0]:
            cr = [r["counted_ratio"] for r in scan]
            L += [f"If electrons were counted: measured / Poisson {min(cr):.2f} to {max(cr):.2f}, median {np.median(cr):.2f}; "
                  f"sigma against the sum, median {np.median([r['counted_relative_to_sum'] for r in scan]):.2f}."]
    if "quiet" in S:
        q = S["quiet"]
        modes = [m for m in ("poisson", "shuffled", "motion") if m in q]
        grp = [g for g in ("named", "scan", "instrument") if g in q[modes[0]]["budgets"][0]]
        L += ["", "## False alarms against the budget", "",
              f"{q[modes[0]]['frames']:,} quiet frames per sequence; CUSUM fires (up / down), and their ratio to the budget.", ""]
        for g in grp:
            L += [f"**{g}**", "", "| budget (frames per false alarm) | expected | " + " | ".join(modes) + " |",
                  "|---|---|" + "---|" * len(modes)]
            for i, row in enumerate(q[modes[0]]["budgets"]):
                cells = []
                for m in modes:
                    r = q[m]["budgets"][i][g]
                    cells.append(f"{r['fires']} ({r['up']} / {r['down']}) = {r['ratio']:.2f}x")
                L.append(f"| {row['budget_frames']:,.0f} | {row[g]['expected']:.1f} | " + " | ".join(cells) + " |")
            L.append("")
        for m in modes:
            oth = {k: v for r in q[m]["budgets"] for k, v in r["other_rule_fires"].items()}
            if oth:
                L.append(f"- {m}: other rules fired at some budget: {oth}")
        if "zlp_motion" in S:
            zm = S["zlp_motion"]
            L.append(f"- Zero-loss motion fitted per burst at {zm['cycles_per_frame']:.6f} cycles per frame: amplitude {zm['amplitude_eV']:.3f} eV "
                     f"(per burst {min(f['amplitude_eV'] for f in zm['fits']):.3f} to {max(f['amplitude_eV'] for f in zm['fits']):.3f}); "
                     f"per-frame position scatter {zm['position_sd_eV']:.3f} eV, {zm['residual_sd_eV']:.3f} eV with the fit removed.")
    for key, head in (("inject", "Changes made of real electrons"), ("switch", "A change between two bursts")):
        if key not in S:
            continue
        J = S[key]
        L += ["", f"## {head}", "", J["description"], "",
              "| change | edge | caught | first to fire | delay, median (range), frames | ms | predicted for that change | capture reaches back to the change | frames from capture start to trigger, median (largest) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for o in J["events"]:
            first = ", ".join(f"{k} ({v})" for k, v in sorted(o["first"].items(), key=lambda kv: -kv[1])) or "none"
            d = (f"{o['median_delay_frames']:.0f} ({o['delay_range_frames'][0]}-{o['delay_range_frames'][1]})"
                 if o["delays"] else "")
            pr = f"{o['predicted']['statistic']}: {o['predicted']['delay_frames']:.0f}" if o.get("predicted") else ""
            what = (f"{o['window_eV'][0]:g}-{o['window_eV'][1]:g} eV x {o['scale']:g}" if o.get("window_eV") else o["label"])
            lb = f"{o['median_depth_frames']:.0f} ({o['max_depth_frames']})" if o["median_depth_frames"] is not None else ""
            L.append(f"| {o['label']}: {what} | {o['edge']} | {o['caught']} of {o['n']} | {first} | {d} | "
                     f"{ms(o['median_delay_frames']) if o['delays'] else ''} | {pr} | {o['holds_change']} of {o['n']} | {lb} |")
        L += ["", f"- {J['frames']:,} frames, {J['fires']} fires, {J['triggers']} triggers, {J['captures']} captures; "
              f"fires not within {J['attribute_frames']:,} frames after a change: {J['unattributed_fires']}."]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--menu", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--engine-test", required=True)
    ap.add_argument("--steps", default="noise,quiet,inject,switch")
    ap.add_argument("--frames", type=int, default=2_000_000, help="frames per quiet sequence")
    ap.add_argument("--budgets", default="1e4,3e4,1e5,3e5")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--title", default="")
    a = ap.parse_args(argv)
    steps = set(a.steps.split(","))
    cfg = load_config(a.config)
    m = cfg["measured"]
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    global AUX_DIR
    AUX_DIR = data / "plan"
    title = a.title or cfg["name"]
    rng = np.random.default_rng(a.seed)

    spectra = np.load(data / "spectra.npy")
    frames = json.loads((data / "frames.json").read_text())
    prep = json.loads((data / "prep.json").read_text())
    prep_plan = json.loads((data / "plan" / "plan.json").read_text())
    cap_all = np.array([r["capture"] for r in frames])
    quiet_caps = m.get("quiet_captures", m["beam_captures"])
    pool = np.nonzero(np.isin(cap_all, quiet_caps))[0]
    cap = cap_all[pool]
    mean_spec = spectra[pool].mean(0)

    menu = json.loads(Path(a.menu).read_text())
    plan, pred = make_plan(cfg, menu, mean_spec, prep_plan, out)
    plan_dir = out / "plan"
    fx = Features(plan)
    feat_all, delta_all = fx(spectra)
    feat, delta = feat_all[pool], delta_all[pool]

    # the fast features against the reference reduction
    red = Reducer(plan, np.zeros((plan["geometry"]["height"], plan["geometry"]["width"]), dtype=np.float32))
    proj, dref = red.project(spectra[:64])
    ref = np.concatenate([proj, red.extra_features(spectra[:64], dref)], axis=1)
    worst = float(np.abs(ref - feat_all[:64]).max() / np.abs(ref).max())
    assert worst < 1e-9, f"fast features differ from reduce_ref: {worst}"

    groups = groups_of(plan)
    restored = [v for k, v in prep["restored_samples_per_capture"].items() if int(k) in m["beam_captures"]]
    S = {"dataset": cfg["name"], "menu": Path(a.menu).name, "frame_period_us": FRAME_S * 1e6,
         "prep": {**{k: prep[k] for k in ("frames", "captures", "hot_pixels", "frames_with_xray_veto", "electrons_per_frame",
                                          "calibration")},
                  "restored_per_frame": float(np.sum(restored) / prep["frames"])},
         "pool": {"frames": int(len(pool)), "captures": quiet_caps,
                  "zlp_offset_eV_mean": float(delta.mean()), "zlp_offset_eV_sd": float(delta.std())},
         "statistics": {g: sum(1 for v in groups.values() if v == g) for g in set(groups.values())},
         "features_check_max_relative_difference": worst,
         "prediction": [{k: e[k] for k in ("statistic", "kind", "frames_per_sample", "counts_per_sample", "value",
                                           "sigma_per_sample") if k in e}
                        | {k: e[k] for k in ("change", "k", "h", "k_down", "h_down", "delay_frames_at_change") if k in e}
                        for e in pred]}
    spath = out / "summary.json"
    if spath.exists():   # keep the steps that are not run again
        old = json.loads(spath.read_text())
        for key in ("noise", "lane", "quiet", "zlp_motion", "inject", "switch", "counted_electrons_per_frame"):
            if key in old:
                S[key] = old[key]

    spec_groups = {f"captures {quiet_caps[0]}-{quiet_caps[-1]} (quiet pool)": mean_spec}
    if m.get("switch_captures"):
        sc = m["switch_captures"]
        spec_groups[f"captures {sc[0]}-{sc[-1]}"] = spectra[np.isin(cap_all, sc)].mean(0)
    fig_spectrum(out / "fig_spectrum.png", fx, spec_groups, plan, f"{title}: mean measured spectrum and what the menu watches")

    if "noise" in steps:
        counted = None
        if (data / "counted.npy").exists():
            cs = np.load(data / "counted.npy")[pool]
            counted = (fx(cs)[0], predict(plan, cs.mean(0)[None].astype(np.float64), ["baseline"], np.zeros((0, len(mean_spec)), dtype=np.float32)))
            S["counted_electrons_per_frame"] = {"lane": float(cs[:, :192].sum(1).mean()), "core": float(cs[:, 192:].sum(1).mean())}
        S["noise"] = noise_table(plan, pred, feat, cap, rng, counted)
        lane_adu = np.load(data / "lane_analog_adu.npy")[pool]
        scale_a = float(m.get("adu_per_electron_zlp_analog", prep["calibration"]["adu_per_electron_zlp_analog"]))
        an = lane_adu.sum(1) / scale_a
        th = spectra[pool][:, :192].sum(1)
        S["lane"] = {"analog_mean": float(an.mean()), "analog_sd": float(an.std()), "analog_poisson": float(math.sqrt(max(th.mean(), 0.0))),
                     "threshold_mean": float(th.mean()), "threshold_sd": float(th.std()), "threshold_poisson": float(math.sqrt(th.mean())),
                     "threshold_adu": float(prep["calibration"]["zlp_threshold_adu"]), "analog_adu_per_electron": scale_a,
                     "analog_sd_adu": float(lane_adu.sum(1).std())}

    budgets = [float(b) for b in a.budgets.split(",")]
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        if "quiet" in steps:
            S["quiet"] = {}
            fib = np.array([r["frame_in_burst"] for r in frames])[pool]
            motion = zlp_motion(feat, cap, fib, fx, float(m.get("mains_cycles_per_frame", 60.0 * FRAME_S)))
            S["zlp_motion"] = {k: v for k, v in motion.items() if k != "residual_position"}
            seqs = {"poisson": lambda: poisson_features(fx, mean_spec, a.frames, rng),
                    "shuffled": lambda: feat[rng.integers(0, len(feat), size=a.frames)],
                    "motion": lambda: motion_features(feat, motion, fx, a.frames, rng)}
            for mode, make in seqs.items():
                S["quiet"][mode] = false_alarms(a.engine_test, plan, plan_dir, make(), budgets, work)
                print(f"quiet {mode}: done", flush=True)

        classes = None
        for key in ("inject", "switch"):
            attribute = int(m.get("attribute_frames", 30000))
            if key not in steps or not m.get(key + "_events" if key == "inject" else "switch_captures"):
                continue
            if key == "inject":
                if classes is None:
                    classes = np.load(data / "classes.npy")
                raw_events = json.loads((ROOT / m["inject_events"]).read_text()) if isinstance(m["inject_events"], str) else m["inject_events"]
                n = int(m["inject_frames"])
                events = menu_eval.load_events(raw_events, n)
                f_run, _ = inject_features(fx, spectra, classes, pool, feat, events, n, rng)
                desc = (f"Frames drawn at random from the quiet pool. Inside an event, the window gains the electrons of "
                        f"k row classes of another measured frame, or loses k of its own ({100 // classes.shape[1]} % per class).")
                x0 = stat_value(plan, feat.mean(0))
                expect = {}
                for e in events:
                    lo, hi = e["window"]
                    sp1 = mean_spec.astype(np.float64).copy()
                    sel = (fx.centers >= lo) & (fx.centers < hi)
                    k = round(abs(e["scale"] - 1.0) * classes.shape[1]) / classes.shape[1]
                    sp1[sel] *= 1.0 + math.copysign(k, e["scale"] - 1.0)
                    expect[e["label"].split("#")[0]] = stat_value(plan, fx(np.array([mean_spec, sp1], dtype=np.float32))[0][1])
                x0 = stat_value(plan, fx(mean_spec[None].astype(np.float32))[0][0])
            else:
                sc = m["switch_captures"]
                other = np.nonzero(np.isin(cap_all, sc))[0]
                n, period = int(m["switch_frames"]), int(m["switch_period_frames"])
                raw_events = [{"label": f"captures {sc[0]}-{sc[-1]}", "start_frame": period, "frames": period,
                               "every_frames": 2 * period}]
                events = menu_eval.load_events(raw_events, n)
                f_run = feat[rng.integers(0, len(feat), size=n)]
                f_other = feat_all[other]
                for e in events:
                    t0, t1 = e["start"], min(e["end"], n)
                    f_run[t0:t1] = f_other[rng.integers(0, len(f_other), size=t1 - t0)]
                desc = (f"Frames drawn at random from captures {quiet_caps[0]}-{quiet_caps[-1]}; every {period:,} frames the run "
                        f"switches to frames of captures {sc[0]}-{sc[-1]} and back.")
                x0 = stat_value(plan, feat.mean(0))
                expect = {events[0]["label"].split("#")[0]: stat_value(plan, f_other.mean(0))}
                attribute = period
            d = run_engine(a.engine_test, plan_dir, f_run, work)
            points = menu_eval.change_points(events, n)
            rows, loose = menu_eval.signal_table(points, d["signals"], d["triggers"], plan, ["baseline"], attribute)
            menu_eval.attach_captures(rows, d["captures"])
            exp_delay = {}
            for c in points:
                lab = c["event"]["label"].split("#")[0]
                x1 = expect[lab]
                exp_delay[(lab, c["edge"])] = (expected_delays(plan, d["tunings"], x0, x1) if c["edge"] == "start"
                                               else expected_delays(plan, d["tunings"], x1, x0))
            ev = summarize_events(rows, points, exp_delay, d["captures"])
            S[key] = {"description": desc, "frames": n, "events": ev, "fires": len(d["signals"]), "triggers": len(d["triggers"]),
                      "captures": len(d["captures"]), "attribute_frames": attribute,
                      "unattributed_fires": [{k: s[k] for k in ("frame", "statistic", "rule", "direction")} for s in loose["signals"]],
                      "table": rows,
                      "tunings_first": {t["statistic"]: t for t in reversed(d["tunings"])}}
            print(f"{key}: done", flush=True)

    if "noise" in S:      # figures from the summary, so `--steps none` redraws them
        fig_noise(out / "fig_noise.png", S["noise"], f"{title}: noise of an m-frame sample, measured frames against Poisson")
    if "quiet" in S:
        fig_false_alarms(out / "fig_false_alarms.png", S["quiet"], f"{title}: false alarms against the budget")
    spath.write_text(json.dumps(S, indent=1))
    write_summary(out, S, f"{title}: trigger menu on measured bursts")


if __name__ == "__main__":
    main()
