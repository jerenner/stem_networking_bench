"""Model and trigger plan for the receiver's synthetic 'spectrum' source (stem_daqiri_rx, source: synthetic).

    python lookback_py/rx_model.py --config configs/rx_lmto.json --out OUT [--menu MENU.json]
                                   [--watch NAME:LO:HI[:CHANGE[:M]] ...]

The receiver simulates full 1024x3840 DoEELS frames on the GPU (rx/stem_synthetic_spectrum.cu): pixel
(row, col) is pedestal + gain * Poisson(E_scene(col) * row_profile(row)) + read noise. This script
computes what it needs from the same LMTO spectrum model as the offline prototype, and the look-back
recorder plan that matches it, so the recorder's reduction returns electrons per stitched column:

    OUT/model/   model.txt, scenes.f32 [scenes, 3840], row_profile.f32 [1024], pedestal.f32 [1024, 3840]
                 -> synthetic.spectrum.model_dir
    OUT/plan/    plan.txt, plan.json, pedestal.f32, row_weight.f32, templates.f32 -> lookback.plan_dir
    OUT/dark.h5  /processed (= pedestal) and /valid_pixel_mask, for the receiver's own corrections
    OUT/expected.json  per statistic: its expected value in every scene, its Poisson-limited sigma per
                 sample, and the k, h and detection delay the trigger will derive

The trigger is a menu (--menu, see configs/menus/): watched quantities, each with rules; scans that watch
every bin of an energy range; and logic that combines them.

  watch   kind fraction  counts in window_eV / all counts
          kind ratio     counts in window_eV / counts in over_eV (a jump ratio or white-line ratio), or
                         / the projection named by "over" (for example "zlp")
          kind centroid  mean energy of the counts in window_eV (eV)
          kind template  how far the spectrum has moved from scene "from" towards scene "to" inside
                         range_eV: sum of counts * log(to / from) / all counts. "reject" lists scenes whose
                         change it must not respond to.
        rules, any of them per watch:
          change / change_eV   CUSUM tuned to this change (relative, or in eV for a centroid; for a
                               template: "fraction" of the way to the target scene), with "direction"
                               up, down or both
          above / below        level rule on the value smoothed over smooth_frames (above_rel /
                               below_rel: relative to the baseline scene's expected value)
          drift / drift_abs    smoothed value further than this from the learned reference
          fast                 the |z| > fast_z rule (default on)
          solo: false          fires only count inside a coincidence or as a veto
  scan    every bin of width_eV, every step_eV, across range_eV becomes a fraction statistic tuned to
          `change`; the scan has one false-alarm budget for all its bins
  coincidence  {"name", "within_frames", "of": ["a+", "b-", "c"]}: all fired within the window
  veto         {"by": statistic, "frames": N}: fires in the N frames after its fire are dropped
  periodic     {"every_frames": N, "frames": M}: capture M frames every N frames, whatever happens
  capture      overrides of the capture settings; holdoff_frames: for that many frames after a trigger
               that captured, further triggers are recorded but capture nothing more

--watch NAME:LO:HI[:CHANGE[:M]] is the short form of one fraction watch (statistic NAME_fraction).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.model import ELECTRON_CHARGE_C, Geometry, SpectrumModel, load_config  # noqa: E402
from lookback_py.plan import build_plan, write_plan_txt  # noqa: E402
from lookback_py.reduce_ref import Reducer  # noqa: E402
from lookback_py.trigger_ref import cusum_arl, cusum_h_for_arl, stat_params  # noqa: E402

SYMMETRIC_POWER = 2.0 / 3.0  # x^(2/3) of a Poisson count has no skew to first order (fractions, scan bins);
#                              ratios of two windows use log x instead (power 0)


def parse_watch(text: str) -> dict:
    parts = text.split(":")
    if len(parts) < 3:
        raise SystemExit(f"--watch {text}: expected NAME:LO:HI[:CHANGE[:FRAMES_PER_SAMPLE]]")
    w = {"name": parts[0], "window_eV": [float(parts[1]), float(parts[2])], "change": 0.10, "frames_per_sample": 8}
    if len(parts) > 3:
        w["change"] = float(parts[3])
    if len(parts) > 4:
        w["frames_per_sample"] = int(parts[4])
    return w


def expand_trigger(cfg: dict, watch: list[dict] | None) -> dict:
    """Turn the watched windows into projections and statistics (in place on a copy of cfg)."""
    cfg = copy.deepcopy(cfg)
    trig = cfg["trigger"]
    watch = watch if watch is not None else trig["watch"]
    trig["watch"] = watch
    names = {p["name"] for p in trig["projections"]}
    for w in watch:
        if w["name"] in names:
            raise SystemExit(f"watched window name {w['name']} clashes with a projection")
        trig["projections"].append({"name": w["name"], "window_eV": list(w["window_eV"])})
        trig["statistics"].append({"name": f"{w['name']}_fraction", "num": w["name"], "den": "total",
                                   "class": "physics", "frames_per_sample": int(w.get("frames_per_sample", 8)),
                                   "change": float(w.get("change", 0.1)),
                                   "info": {"kind": "fraction", "window_eV": list(w["window_eV"])}})
    return cfg


DIRECTIONS = {"both": 0, "up": 1, "down": -1, 0: 0, 1: 1, -1: -1}


def template_weights(stitched: np.ndarray, total_w: np.ndarray, centers: np.ndarray, scenes: list[str],
                     entry: dict) -> np.ndarray:
    """log(to / from) of the two scenes' shapes inside range_eV, made blind to the `reject` scenes."""
    def shape(name):
        if name not in scenes:
            raise SystemExit(f"template {entry['name']}: unknown scene {name}")
        s = stitched[scenes.index(name)]
        return s / float(total_w @ s)

    p, q = shape(entry["from"]), shape(entry["to"])
    lo, hi = entry["range_eV"]
    sel = (centers >= lo) & (centers <= hi)
    eps = 1e-9 * float(p.max())
    w = np.where(sel, np.log((q + eps) / (p + eps)), 0.0)
    for name in entry.get("reject", []):
        r = shape(name)
        u = np.where(sel, (r - p) / (p + eps), 0.0)
        w = w - float(w @ (r - p)) / float(u @ (r - p)) * u
    return w.astype(np.float32)


def expand_menu(cfg: dict, menu: dict, stitched: np.ndarray, centers: np.ndarray, disp: float) -> tuple[dict, np.ndarray]:
    """Turn a trigger menu into projections, extra features, statistics and logic.

    Returns (a copy of cfg with trigger.* filled in, template weights [rows, columns] float32).
    """
    cfg = copy.deepcopy(cfg)
    trig = cfg["trigger"]
    trig["watch"] = []
    trig["menu"] = menu
    trig.setdefault("features", [])
    if "false_alarm_frames" in menu and not cfg.get("_budget_from_command_line"):
        trig["cusum"]["false_alarm_frames"] = float(menu["false_alarm_frames"])
    trig["capture"].update(menu.get("capture", {}))
    trig["cusum"].update(menu.get("cusum", {}))
    scenes = [s["name"] for s in cfg["scenes"]]
    proj_names = {p["name"] for p in trig["projections"]}
    a = centers - 0.5 * disp
    tot = next(p for p in trig["projections"] if p["name"] == "total")["window_eV"]
    total_w = np.clip(np.minimum(a + disp, tot[1]) - np.maximum(a, tot[0]), 0.0, None) / disp
    templates = []

    def add_projection(name, window, weight="flat"):
        if name in proj_names:
            raise SystemExit(f"menu: name {name} is used twice")
        proj_names.add(name)
        trig["projections"].append({"name": name, "window_eV": [float(window[0]), float(window[1])], "weight": weight})

    def rules(entry: dict, st: dict):
        for key in ("frames_per_sample", "ewma_frames", "cusum", "fast", "smooth_frames", "solo"):
            if key in entry:
                st[key] = entry[key]
        st.setdefault("frames_per_sample", 8)
        if "direction" in entry:
            st["direction"] = DIRECTIONS[entry["direction"]]
        if "false_alarm_frames" in entry:
            st["fa_frames"] = float(entry["false_alarm_frames"])
        for key in ("above", "below", "above_rel", "below_rel", "hysteresis", "drift"):
            if key in entry:
                st[key] = float(entry[key])
        if "drift_abs" in entry:
            st["drift"], st["drift_abs"] = float(entry["drift_abs"]), True
        if not any(k in st for k in ("change",)) and "cusum" not in entry:
            st["cusum"] = False  # no change given: level, drift and fast rules only
        return st

    for w in menu.get("watch", []):
        kind, name = w.get("kind", "fraction"), w["name"]
        st = {"name": name, "class": "physics", "info": {"kind": kind}}
        if kind == "fraction":
            add_projection(name, w["window_eV"])
            st.update({"num": name, "den": "total"})
            st["info"]["window_eV"] = list(w["window_eV"])
            if w.get("symmetric", True):
                st["power"] = SYMMETRIC_POWER
        elif kind == "ratio":
            add_projection(name, w["window_eV"])
            st["info"]["window_eV"] = list(w["window_eV"])
            if w.get("symmetric", True):
                st["power"] = 0.0  # log of the ratio
            if "over" in w:
                st.update({"num": name, "den": w["over"]})
                st["info"]["over"] = w["over"]
            else:
                add_projection(name + "_over", w["over_eV"])
                st.update({"num": name, "den": name + "_over"})
                st["info"]["over_eV"] = list(w["over_eV"])
        elif kind == "centroid":
            add_projection(name + "_n", w["window_eV"])
            add_projection(name + "_E", w["window_eV"], "energy")
            st.update({"num": name + "_E", "den": name + "_n"})
            st["info"]["window_eV"] = list(w["window_eV"])
        elif kind == "template":
            trig["features"].append({"name": name + "_score", "type": "template", "row": len(templates)})
            templates.append(template_weights(stitched, total_w, centers, scenes, w))
            st.update({"num": name + "_score", "den": "total"})
            st["info"].update({k: w[k] for k in ("from", "to", "range_eV", "reject") if k in w})
            # x = sum(w * counts) / total: the change from scene "from" to scene "to" is known
            p = stitched[scenes.index(w["from"])]
            q = stitched[scenes.index(w["to"])]
            wt = templates[-1].astype(np.float64)
            shift = float(wt @ q) / float(total_w @ q) - float(wt @ p) / float(total_w @ p)
            st["info"]["full_shift"] = shift
            if "fraction" in w:
                st.update({"change": float(w["fraction"]) * abs(shift), "change_abs": True})
        else:
            raise SystemExit(f"menu: unknown watch kind {kind}")
        if "change_eV" in w:
            st.update({"change": float(w["change_eV"]), "change_abs": True})
        elif "change_abs" in w:
            st.update({"change": float(w["change_abs"]), "change_abs": True})
        elif "change" in w:
            st["change"] = float(w["change"])
        trig["statistics"].append(rules(w, st))

    for sc in menu.get("scan", []):
        lo, hi = sc["range_eV"]
        width, step = float(sc["width_eV"]), float(sc.get("step_eV", sc["width_eV"]))
        starts = [lo + i * step for i in range(int(math.floor((hi - width - lo) / step + 1e-9)) + 1)]
        budget = float(sc.get("false_alarm_frames", trig["cusum"]["false_alarm_frames"]))
        for b0 in starts:
            name = f"{sc['name']}_{b0:g}"
            trig["features"].append({"name": name, "type": "bin", "window_eV": [b0, b0 + width]})
            st = {"name": name, "class": "scan", "num": name, "den": "total",
                  "frames_per_sample": int(sc.get("frames_per_sample", 16)), "change": float(sc["change"]),
                  "fa_frames": budget * len(starts), "fast": bool(sc.get("fast", False)),
                  "info": {"kind": "scan", "scan": sc["name"], "window_eV": [b0, b0 + width]}}
            if sc.get("symmetric", True):
                st["power"] = SYMMETRIC_POWER
            if "direction" in sc:
                st["direction"] = DIRECTIONS[sc["direction"]]
            if "ewma_frames" in sc:
                st["ewma_frames"] = sc["ewma_frames"]
            if "solo" in sc:
                st["solo"] = sc["solo"]
            trig["statistics"].append(st)

    logic = {"coincidences": [], "vetoes": [], "periodic": menu.get("periodic")}
    for c in menu.get("coincidence", []):
        members = []
        for m in c["of"]:
            d = 1 if m.endswith("+") else -1 if m.endswith("-") else 0
            members.append({"statistic": m.rstrip("+-") if d else m, "direction": d})
        logic["coincidences"].append({"name": c["name"], "within_frames": int(c["within_frames"]), "members": members})
    for v in menu.get("veto", []):
        logic["vetoes"].append({"statistic": v["by"], "frames": int(v["frames"])})
    trig["logic"] = logic
    tmpl = np.array(templates, dtype=np.float32) if templates else np.zeros((0, len(centers)), dtype=np.float32)
    return cfg, tmpl


def predict(plan: dict, stitched: np.ndarray, scenes: list[str], templates: np.ndarray) -> list[dict]:
    """Expected value, Poisson sigma and trigger tuning of every statistic, from the scene spectra.

    A statistic is x = A / B with A = a . n and B = b . n linear in the counts n per column (Poisson), so
    var(x) = x^2 (a^2.l / A^2 + b^2.l / B^2 - 2 ab.l / (A B)) for expected counts l per sample.
    """
    red = Reducer(plan, np.zeros((plan["geometry"]["height"], plan["geometry"]["width"]), dtype=np.float32))
    red.templates = templates
    W = red.feature_weights()
    params = stat_params(plan)
    out = []
    for st, p in zip(plan["statistics"], params):
        a, b = W[p.num], W[p.den]
        lam = stitched[0] * p.m
        A, B = float(a @ lam), float(b @ lam)
        x = A / B
        var = x * x * (float((a * a) @ lam) / (A * A) + float((b * b) @ lam) / (B * B) - 2.0 * float((a * b) @ lam) / (A * B))
        sigma = math.sqrt(var)
        values = [float(a @ s) / float(b @ s) for s in stitched]
        e = {"statistic": st["name"], "kind": st.get("info", {}).get("kind", ""), "info": st.get("info", {}),
             "frames_per_sample": p.m, "counts_per_sample": A if st.get("info", {}).get("kind") != "template" else None,
             "value": x, "sigma_per_sample": sigma, "relative_sigma_per_sample": sigma / abs(x) if x else None,
             "scene_values": dict(zip(scenes, values)),
             "scene_shift_sigma": {n: (v - x) / sigma for n, v in zip(scenes, values)}}
        if p.change > 0:
            def tr(v):
                return math.log(abs(v)) if p.power == 0.0 else abs(v) ** p.power

            # sigma of y = x^power (log x for power 0), by the delta method
            sy = sigma / abs(x) if p.power == 0.0 else sigma * p.power * abs(x) ** (p.power - 1.0)
            y = tr(x)
            if st.get("change_abs"):
                dp = dn = p.change
            elif p.power == 0.0:
                dp, dn = math.log(1 + p.change), -math.log(1 - p.change)
            else:
                dp, dn = y * ((1 + p.change) ** p.power - 1), y * (1 - max(1 - p.change, 0.0) ** p.power)
            ku, kd = 0.5 * dp / sy, 0.5 * dn / sy
            hu, hd = cusum_h_for_arl(ku, p.arl), cusum_h_for_arl(kd, p.arl)
            k, h = (ku, hu) if p.flags & 1 else (kd, hd)
            e.update({"change": p.change, "change_abs": bool(st.get("change_abs", False)), "power": p.power,
                      "k": ku, "h": hu, "k_down": kd, "h_down": hd, "arl_samples_per_direction": p.arl,
                      "delay_frames_at_change": cusum_arl(k, h, 2 * k) * p.m,
                      "delay_frames_at_2x_change": cusum_arl(k, h, 4 * k) * p.m,
                      "delay_frames_at_half_change": cusum_arl(k, h, k) * p.m, "scene_delay_frames": {}})
            for n, v in zip(scenes[1:], values[1:]):
                d = (tr(v) - y) / sy
                kk, hh = (ku, hu) if d > 0 else (kd, hd)
                armed = p.flags & (1 if d > 0 else 2)
                e["scene_delay_frames"][n] = cusum_arl(kk, hh, abs(d)) * p.m if armed and abs(d) > kk else None
        if p.flags & (8 | 16 | 32):
            sd_s = sigma * math.sqrt(p.smooth_alpha / (2.0 - p.smooth_alpha))  # sd of the smoothed value
            e["smoothed_sigma"] = sd_s
            if p.flags & 8:
                e["above"], e["above_margin_sigma"] = p.level_above, (p.level_above - x) / sd_s
            if p.flags & 16:
                e["below"], e["below_margin_sigma"] = p.level_below, (x - p.level_below) / sd_s
            if p.flags & 32:
                limit = p.drift if p.flags & 128 else p.drift * abs(x)
                sd_ref = sigma / math.sqrt(p.relearn_n)
                e["drift"], e["drift_margin_sigma"] = limit, limit / math.hypot(sd_s, sd_ref)
        out.append(e)
    return out


def scene_state(cfg: dict, scene: dict) -> dict:
    sp = cfg["specimen"]
    st = {"m": float(scene.get("thickness_over_lambda", sp["thickness_over_lambda"])),
          "scales": dict(scene.get("scales", {})),
          "white_lines": {k: dict(v) for k, v in sp.get("white_lines", {}).items()}}
    for edge, change in scene.get("white_lines", {}).items():
        st["white_lines"][edge].update({k: float(v) for k, v in change.items()})
    return st


def window_counts(stitched: np.ndarray, centers: np.ndarray, disp: float, lo: float, hi: float) -> float:
    """Expected counts in [lo, hi] eV with the recorder's fractional bin overlap (flat weight, no shift)."""
    a = centers - 0.5 * disp
    ov = np.clip(np.minimum(a + disp, hi) - np.maximum(a, lo), 0.0, None) / disp
    return float((stitched * ov).sum())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--watch", action="append", help="NAME:LO:HI[:CHANGE[:FRAMES_PER_SAMPLE]] (repeatable)")
    ap.add_argument("--menu", help="trigger menu (JSON, see configs/menus/); replaces the watch list")
    ap.add_argument("--false-alarm-frames", type=float, help="override the false-alarm budget of the config and the menu")
    ap.add_argument("--no-dark", action="store_true", help="skip dark.h5")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    if a.false_alarm_frames:
        cfg["trigger"]["cusum"]["false_alarm_frames"] = a.false_alarm_frames
        cfg["_budget_from_command_line"] = True  # wins over the menu's own budget
    geom = Geometry.from_cfg(cfg)
    det = cfg["detector"]
    out = Path(a.out)
    (out / "model").mkdir(parents=True, exist_ok=True)
    (out / "plan").mkdir(parents=True, exist_ok=True)

    # Expected electrons per stitched column per frame, per scene.
    model = SpectrumModel(cfg)
    period_s = float(cfg["timing"]["frame_period_us"]) * 1e-6
    electrons = float(cfg["beam"]["current_pA"]) * 1e-12 / ELECTRON_CHARGE_C * period_s
    stitched, raw = [], []
    for scene in cfg["scenes"]:
        s = model.column_probabilities(scene_state(cfg, scene)) * electrons
        stitched.append(s)
        raw.append(geom.stitched_to_raw_expected(s))
    stitched = np.array(stitched)
    raw = np.array(raw, dtype=np.float32)

    # Beam row profile: Gaussian over the imaging rows, nothing on the reference rows.
    rows = np.arange(geom.height)
    prof = np.exp(-0.5 * ((rows - float(cfg["beam"]["profile_center_row"])) / float(cfg["beam"]["profile_sigma_rows"])) ** 2)
    imaging = np.zeros(geom.height, dtype=bool)
    imaging[geom.imaging_rows] = True
    prof[~imaging] = 0.0
    prof = (prof / prof.sum()).astype(np.float32)

    rng = np.random.default_rng(int(det.get("seed", 1)))
    pedestal = (float(det["pedestal_adu"]) + float(det["pedestal_rms_adu"])
                * rng.standard_normal((geom.height, geom.width))).astype(np.float32)

    m = out / "model"
    raw.tofile(m / "scenes.f32")
    prof.tofile(m / "row_profile.f32")
    pedestal.tofile(m / "pedestal.f32")
    lines = [f"# synthetic spectrum model for stem_daqiri_rx (rx_model.py from {cfg['_path']})",
             f"height {geom.height}", f"width {geom.width}", f"zlp_width {geom.zlp_width}",
             f"zlp_lanes {geom.zlp_lanes}", f"zlp_lane_width {geom.zlp_lane_width}",
             f"dispersion_eV {model.dispersion!r}", f"zlp_column {model.zlp_column!r}",
             f"gain_core_adu {float(det['gain_core_adu'])!r}", f"gain_zlp_adu {float(det['gain_zlp_adu'])!r}",
             f"read_noise_adu {float(det['read_noise_adu'])!r}", f"adc_max {int(det['adc_max'])}",
             f"scenes {len(cfg['scenes'])}"]
    lines += [f"scene {i} {s['name']}" for i, s in enumerate(cfg["scenes"])]
    (m / "model.txt").write_text("\n".join(lines) + "\n")

    # Trigger: the menu, or the watched windows.
    centers = model.column_centers_eV
    disp = model.dispersion
    scene_names = [s["name"] for s in cfg["scenes"]]
    if a.menu:
        cfg, templates = expand_menu(cfg, json.loads(Path(a.menu).read_text()), stitched, centers, disp)
    else:
        cfg = expand_trigger(cfg, [parse_watch(w) for w in a.watch] if a.watch else None)
        templates = np.zeros((0, len(centers)), dtype=np.float32)

    # Recorder plan: known gains, so no calibration; pedestal = the generator's.
    plan = build_plan(cfg)
    plan["reduction"]["adu_per_electron_core"] = float(det["gain_core_adu"])
    plan["reduction"]["adu_per_electron_zlp"] = float(det["gain_zlp_adu"])
    # Levels given relative to the baseline scene, and default hysteresis (4 sigma of the smoothed value).
    pred = {e["statistic"]: e for e in predict(plan, stitched, scene_names, templates)}
    for st in plan["statistics"]:
        e = pred[st["name"]]
        for key in ("above", "below"):
            if st.get(key + "_rel") is not None:
                st[key] = float(st.pop(key + "_rel")) * e["value"]
        if (st.get("above") is not None or st.get("below") is not None) and st.get("hysteresis") is None:
            mm = st["frames_per_sample"]
            alpha = 1.0 / max(1, int(float(st.get("smooth_frames", 512)) / mm))
            st["hysteresis"] = 4.0 * e["sigma_per_sample"] * math.sqrt(alpha / (2.0 - alpha))
    p = out / "plan"
    pedestal.tofile(p / "pedestal.f32")
    w = prof[geom.imaging_rows]
    (w / w.sum()).astype(np.float32).tofile(p / "row_weight.f32")
    if len(templates):
        templates.tofile(p / "templates.f32")
    (p / "plan.json").write_text(json.dumps(plan, indent=1))
    write_plan_txt(plan, p / "plan.txt")

    if not a.no_dark:
        import h5py
        with h5py.File(out / "dark.h5", "w") as f:
            f.create_dataset("processed", data=pedestal)
            f.create_dataset("valid_pixel_mask", data=np.ones_like(pedestal))

    # Expected counts and the trigger tuning that follows from them (Poisson noise only).
    proj = {pr["name"]: pr["window_eV"] for pr in plan["projections"]}
    exp = {"electrons_per_frame": electrons, "scenes": scene_names, "window_counts_per_frame": {},
           "statistics": predict(plan, stitched, scene_names, templates)}
    for name, (lo, hi) in proj.items():
        exp["window_counts_per_frame"][name] = [window_counts(stitched[i], centers, disp, lo, hi)
                                                for i in range(len(stitched))]
    scans = {}
    for e in exp["statistics"]:
        if e["kind"] == "scan":
            scans.setdefault(e["info"]["scan"], []).append(e)
            continue
        unit = " eV" if e["kind"] == "centroid" else ""
        rel = f" ({100 * e['relative_sigma_per_sample']:.1f} %)" if e["kind"] in ("fraction", "ratio") else ""
        print(f"{e['statistic']} [{e['kind']}]: {e['value']:.5g}{unit}, sigma {e['sigma_per_sample']:.3g}{unit}{rel} "
              f"per {e['frames_per_sample']}-frame sample")
        if "k" in e:
            ch = f"{e['change']:.3g}{unit}" if e["change_abs"] else f"{100 * e['change']:.3g} %"
            print(f"    cusum tuned to {ch}: k {e['k']:.3f}, h {e['h']:.1f}, delay ~{e['delay_frames_at_change']:.0f} "
                  f"frames (2x the change ~{e['delay_frames_at_2x_change']:.0f})")
        for n in scene_names[1:]:
            d = e.get("scene_delay_frames", {}).get(n)
            print(f"    scene {n}: {e['scene_shift_sigma'][n]:+.2f} sigma per sample"
                  + (f", cusum delay ~{d:.0f} frames" if d else ""))
        for key in ("above", "below", "drift"):
            if key in e:
                print(f"    {key} {e[key]:.5g}: {e[key + '_margin_sigma']:.1f} sigma of the smoothed value from the baseline")
    for name, bins in scans.items():
        cnt = [b["counts_per_sample"] for b in bins]
        dl = [b["delay_frames_at_change"] for b in bins]
        print(f"scan {name}: {len(bins)} bins, {min(cnt):.0f}-{max(cnt):.0f} counts per {bins[0]['frames_per_sample']}-frame "
              f"sample, {100 * bins[0]['change']:.0f} % change: k {min(b['k'] for b in bins):.2f}-{max(b['k'] for b in bins):.2f}, "
              f"h {min(b['h'] for b in bins):.1f}-{max(b['h'] for b in bins):.1f}, delay ~{min(dl):.0f}-{max(dl):.0f} frames")
    (out / "expected.json").write_text(json.dumps(exp, indent=1))
    peak = float((raw.max(axis=1)[:, None] * prof.max()).max())
    print(f"{electrons:.0f} electrons/frame; peak pixel {peak:.1f} e "
          f"({float(det['pedestal_adu']) + peak * float(det['gain_zlp_adu']):.0f} ADU in the ZLP); "
          f"wrote {m}, {p}" + ("" if a.no_dark else f", {out / 'dark.h5'}"))


if __name__ == "__main__":
    main()
