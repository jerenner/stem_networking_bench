"""Build the reduction/trigger plan shared by the Python reference and the CUDA recorder.

Usage:
    python lookback_py/plan.py --config configs/small_lmto.json --run RUN_DIR [--out RUN_DIR/plan]

Writes into OUT:
    plan.json      everything, for the Python reference and evaluation
    plan.txt       the same as "key value ..." lines for the C++ side
    pedestal.f32   dark-frame estimate [height, width] float32 (copied from the run)
    row_weight.f32 beam row profile over the imaging rows (sums to 1), for the X-ray veto correction
    calibration.json

The ADU-per-electron scales of the two sums (thresholded/capped core sum and
analog ZLP sum) are calibrated on the first --cal-frames frames of the run
(the quiet warm-up period, as one would use a short calibration acquisition)
against the simulation's detected-electron truth, excluding columns near
X-ray hits.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.model import Geometry, load_config, resolve_path  # noqa: E402
from lookback_py.reduce_ref import Reducer  # noqa: E402


# Optional per-statistic settings (plan.json key, type); written to plan.txt as "statopt NAME key value".
STAT_OPTIONS = (("direction", int), ("power", float), ("change_abs", bool), ("fa_frames", float), ("above", float),
                ("below", float), ("hysteresis", float), ("drift", float), ("drift_abs", bool),
                ("smooth_frames", float), ("solo", bool))


def build_plan(cfg: dict) -> dict:
    geom = Geometry.from_cfg(cfg)
    trig = cfg["trigger"]
    det = cfg["detector"]
    if "gain_core_adu" in det:  # receiver synthetic source (rx_model.py): one fixed deposit per electron
        nominal_core = float(det["gain_core_adu"])
    else:
        assets = np.load(resolve_path(det["assets"]))
        mean_pairs = float(assets["pairs_per_electron"].mean())
        nominal_core = float(det["gain_adu_per_pair_core"]) * mean_pairs

    features = []
    for ft in trig.get("features", []):  # extra features: scan bins and template scores (rx_model.py)
        if ft["type"] == "bin":
            features.append({"name": ft["name"], "type": "bin", "window_eV": [float(v) for v in ft["window_eV"]]})
        else:
            features.append({"name": ft["name"], "type": "template", "row": int(ft["row"])})
    names = [p["name"] for p in trig["projections"]] + [f["name"] for f in features]
    if len(set(names)) != len(names):
        raise SystemExit("plan: projection and feature names must be unique")
    index = {n: i for i, n in enumerate(names)}
    projections = []
    for p in trig["projections"]:
        projections.append({"name": p["name"], "window_eV": [float(v) for v in p["window_eV"]],
                            "weight": p.get("weight", "flat"), "align": bool(p.get("align", True))})
    statistics = []
    for st in trig["statistics"]:
        entry = {"name": st["name"], "class": st["class"],
                 "num": st["num"], "den": st["den"],
                 "num_index": index[st["num"]], "den_index": index[st["den"]],
                 "frames_per_sample": int(st.get("frames_per_sample", 1)),
                 "cusum": bool(st.get("cusum", True)), "fast": bool(st.get("fast", True)),
                 "ewma_frames": float(st.get("ewma_frames", trig["cusum"]["ewma_frames"])),
                 "change": float(st.get("change", 0.0))}
        for key, kind in STAT_OPTIONS:  # only the options that are set, so older plans stay unchanged
            if st.get(key) is not None:
                entry[key] = kind(st[key])
        for key in ("above_rel", "below_rel", "info"):  # resolved or used by rx_model.py and the evaluation
            if st.get(key) is not None:
                entry[key] = st[key]
        statistics.append(entry)
    stat_names = {st["name"] for st in statistics}
    logic = {k: v for k, v in trig.get("logic", {}).items() if v}
    for c in logic.get("coincidences", []):
        for m in c["members"]:
            if m["statistic"] not in stat_names:
                raise SystemExit(f"coincidence {c['name']}: unknown statistic {m['statistic']}")
    for v in logic.get("vetoes", []):
        if v["statistic"] not in stat_names:
            raise SystemExit(f"veto: unknown statistic {v['statistic']}")
    al = trig["alignment"]
    return {
        "schema": "lookback-plan-v1",
        "config": cfg["_path"],
        "geometry": {
            "height": geom.height, "width": geom.width, "half_rows": geom.half_rows,
            "imaging_top": list(geom.imaging_top), "imaging_bottom": list(geom.imaging_bottom),
            "blr_top": list(geom.blr_top), "blr_bottom": list(geom.blr_bottom),
            "zlp_width": geom.zlp_width, "zlp_lanes": geom.zlp_lanes, "zlp_lane_width": geom.zlp_lane_width,
            "zlp_group_columns": geom.zlp_group_columns, "core_group_columns": geom.core_group_columns,
        },
        "reduction": {
            "core_threshold_adu": float(trig["reduction"]["core_threshold_adu"]),
            "core_cap_electrons": float(trig["reduction"]["core_cap_electrons"]),
            "core_cap_adu": float(trig["reduction"]["core_cap_electrons"]) * nominal_core,
            "xray_sum3x3_threshold_adu": float(trig["reduction"]["xray_sum3x3_threshold_adu"]),
            "xray_veto_radius": int(trig["reduction"]["xray_veto_radius"]),
            "nominal_core_adu_per_electron": nominal_core,
            "zlp_threshold_adu": float(trig["reduction"].get("zlp_threshold_adu", 0.0)),
            "adu_per_electron_core": 1.0,
            "adu_per_electron_zlp": 1.0,
        },
        "spectrum": {
            "dispersion_eV": float(cfg["spectrometer"]["dispersion_eV_per_column"]),
            "zlp_column": float(cfg["spectrometer"]["zlp_stitched_column"]),
            "columns": geom.stitched_columns,
        },
        "projections": projections,
        "features": features,
        "logic": logic,
        "alignment": {"num": al["num"], "den": al["den"], "num_index": index[al["num"]], "den_index": index[al["den"]]},
        "statistics": statistics,
        "cusum": {k: v for k, v in trig["cusum"].items() if k != "note"},
        "capture": {k: v for k, v in trig["capture"].items() if k != "note"},
        "frames_per_bucket": int(cfg["timing"]["frames_per_bucket"]),
    }


def xray_mask(hits: np.ndarray, frames: int, width: int, start: int, halo: int = 6) -> np.ndarray:
    mask = np.ones((frames, width), dtype=bool)
    for f, _row, col, _q in hits:
        f = int(f) - start
        if 0 <= f < frames:
            mask[f, max(0, int(col) - halo):int(col) + halo + 1] = False
    return mask


def row_profile(plan: dict, frames, pedestal: np.ndarray, n_cal: int) -> np.ndarray:
    """Beam row profile over the imaging rows from thresholded core-loss hits (X-ray pixels excluded)."""
    red = Reducer(plan, pedestal)
    counts = np.zeros(red.r1 - red.r0, dtype=np.float64)
    for s in range(0, n_cal, 32):
        x = np.asarray(frames[s:min(s + 32, n_cal)]).astype(np.float32) - red.ped[None]
        veto = red.xray_veto(x)
        hits = (x[:, red.r0:red.r1, red.zw:] > red.thr) & ~veto
        counts += hits.sum(axis=(0, 2))
    return (counts / counts.sum()).astype(np.float32)


def calibrate(plan: dict, run: Path, pedestal: np.ndarray, n_cal: int) -> tuple[dict, np.ndarray]:
    truth = json.loads((run / "truth.json").read_text())
    h, w = truth["height"], truth["width"]
    n_cal = min(n_cal, truth["frames"])
    frames = np.memmap(run / "frames.u16", dtype=np.uint16, mode="r", shape=(truth["frames"], h, w))
    electrons = np.fromfile(run / "truth_electrons.u16", dtype=np.uint16).reshape(truth["frames"], w)
    hits = np.load(run / "truth_frames.npz")["xray_hits"]
    row_weight = row_profile(plan, frames, pedestal, n_cal)
    red = Reducer(plan, pedestal, row_weight)
    sums = np.concatenate([red.column_sums_adu(np.asarray(frames[s:s + 32]))[0] for s in range(0, n_cal, 32)])[:n_cal]
    ok = xray_mask(hits, n_cal, w, 0)
    e = electrons[:n_cal].astype(np.float64)
    zw = plan["geometry"]["zlp_width"]
    core = sums[:, zw:][ok[:, zw:]].sum() / e[:, zw:][ok[:, zw:]].sum()
    zlp = sums[:, :zw][ok[:, :zw]].sum() / e[:, :zw][ok[:, :zw]].sum()
    cal = {"frames": n_cal, "adu_per_electron_core": float(core), "adu_per_electron_zlp": float(zlp),
           "core_electrons": float(e[:, zw:][ok[:, zw:]].sum()), "zlp_electrons": float(e[:, :zw][ok[:, :zw]].sum()),
           "masked_fraction": float(1.0 - ok.mean())}
    return cal, row_weight


def fmt(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def write_plan_txt(plan: dict, path: Path):
    g, r, sp, c, cap = plan["geometry"], plan["reduction"], plan["spectrum"], plan["cusum"], plan["capture"]
    lines = [f"# lookback plan for C++ (generated by plan.py from {plan['config']})"]
    for key in ("height", "width", "half_rows", "zlp_width", "zlp_lanes", "zlp_lane_width",
                "zlp_group_columns", "core_group_columns"):
        lines.append(f"{key} {g[key]}")
    for key in ("imaging_top", "imaging_bottom", "blr_top", "blr_bottom"):
        lines.append(f"{key} {g[key][0]} {g[key][1]}")
    for key in ("core_threshold_adu", "core_cap_adu", "adu_per_electron_core", "adu_per_electron_zlp",
                "xray_sum3x3_threshold_adu"):
        lines.append(f"{key} {fmt(float(r[key]))}")
    lines.append(f"xray_veto_radius {int(r['xray_veto_radius'])}")
    if float(r.get("zlp_threshold_adu", 0.0)) > 0:  # only when set, so older plans stay unchanged
        lines.append(f"zlp_threshold_adu {fmt(float(r['zlp_threshold_adu']))}")
    lines.append(f"dispersion_eV {fmt(sp['dispersion_eV'])}")
    lines.append(f"zlp_column {fmt(sp['zlp_column'])}")
    lines.append(f"columns {sp['columns']}")
    lines.append(f"align {plan['alignment']['num_index']} {plan['alignment']['den_index']}")
    for p in plan["projections"]:
        lines.append(f"projection {p['name']} {fmt(p['window_eV'][0])} {fmt(p['window_eV'][1])} "
                     f"{1 if p['weight'] == 'energy' else 0} {fmt(p['align'])}")
    for ft in plan.get("features", []):
        if ft["type"] == "bin":
            lines.append(f"bin {ft['name']} {fmt(ft['window_eV'][0])} {fmt(ft['window_eV'][1])}")
        else:
            lines.append(f"template {ft['name']} {ft['row']}")
    for st in plan["statistics"]:
        line = (f"statistic {st['name']} {st['class']} {st['num_index']} {st['den_index']} "
                f"{st['frames_per_sample']} {fmt(st['cusum'])} {fmt(st['fast'])} {fmt(float(st['ewma_frames']))}")
        if float(st.get("change", 0.0)) > 0:
            line += f" {fmt(float(st['change']))}"
        lines.append(line)
        opts = [f"{key} {fmt(kind(st[key]))}" for key, kind in STAT_OPTIONS if st.get(key) is not None]
        if opts:
            lines.append(f"statopt {st['name']} " + " ".join(opts))
    logic = plan.get("logic", {})
    for co in logic.get("coincidences", []):
        members = " ".join(f"{m['statistic']}:{'+' if m.get('direction', 0) > 0 else '-' if m.get('direction', 0) < 0 else '*'}"
                           for m in co["members"])
        lines.append(f"coincidence {co['name']} {int(co['within_frames'])} {members}")
    for v in logic.get("vetoes", []):
        lines.append(f"veto {v['statistic']} {int(v['frames'])}")
    if logic.get("periodic"):
        lines.append(f"periodic {int(logic['periodic']['every_frames'])} {int(logic['periodic']['frames'])}")
    for key in ("warmup_frames", "relearn_frames", "settle_frames", "fast_consecutive"):
        lines.append(f"{key} {int(c[key])}")
    for key in ("ewma_frames", "baseline_freeze_fraction", "update_gate_z", "k", "h", "z_clip", "fast_z", "min_denominator"):
        lines.append(f"{key} {fmt(float(c[key]))}")
    if float(c.get("false_alarm_frames", 0.0)) > 0:
        lines.append(f"false_alarm_frames {fmt(float(c['false_alarm_frames']))}")
    if not c.get("freeze_variance", True):
        lines.append("freeze_variance 0")
    for key in ("pre_frames", "post_frames", "onset_margin_frames", "spectra_pre_frames"):
        lines.append(f"{key} {int(cap[key])}")
    if int(cap.get("holdoff_frames", 0)) > 0:
        lines.append(f"holdoff_frames {int(cap['holdoff_frames'])}")
    lines.append(f"frames_per_bucket {plan['frames_per_bucket']}")
    path.write_text("\n".join(lines) + "\n")


def load_plan(plan_dir) -> tuple[dict, np.ndarray, np.ndarray]:
    """(plan, pedestal [H, W] float32, row weights [imaging rows] float32)."""
    plan_dir = Path(plan_dir)
    plan = json.loads((plan_dir / "plan.json").read_text())
    g = plan["geometry"]
    ped = np.fromfile(plan_dir / "pedestal.f32", dtype=np.float32).reshape(g["height"], g["width"])
    row_weight = np.fromfile(plan_dir / "row_weight.f32", dtype=np.float32)
    return plan, ped, row_weight


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cal-frames", type=int, default=256)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "plan"
    out.mkdir(parents=True, exist_ok=True)

    plan = build_plan(cfg)
    g = plan["geometry"]
    pedestal = np.fromfile(run / "pedestal_est.f32", dtype=np.float32).reshape(g["height"], g["width"])
    cal, row_weight = calibrate(plan, run, pedestal, args.cal_frames)
    row_weight.tofile(out / "row_weight.f32")
    plan["reduction"]["adu_per_electron_core"] = cal["adu_per_electron_core"]
    plan["reduction"]["adu_per_electron_zlp"] = cal["adu_per_electron_zlp"]
    plan["calibration"] = cal

    shutil.copyfile(run / "pedestal_est.f32", out / "pedestal.f32")
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    (out / "calibration.json").write_text(json.dumps(cal, indent=1))
    write_plan_txt(plan, out / "plan.txt")
    print(f"calibrated on {cal['frames']} frames: core {cal['adu_per_electron_core']:.2f} ADU/e "
          f"(nominal deposit {plan['reduction']['nominal_core_adu_per_electron']:.1f}), "
          f"ZLP {cal['adu_per_electron_zlp']:.2f} ADU/e; x-ray mask {100 * cal['masked_fraction']:.2f}% of columns")
    print(f"wrote {out}/plan.json, plan.txt, pedestal.f32, row_weight.f32")


if __name__ == "__main__":
    main()
