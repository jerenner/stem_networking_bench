"""Measured DoEELS bursts -> per-frame spectra, with the recorder's own reduction.

    python -I lookback_py/measured_prep.py --config configs/measured_chip_a.json --out data/measured/chip_a
                                           [--stage frames|hot|reduce|all] [--captures N ...]

The raw bursts (stem_burst_rx0_N_raw.h5: 128 frames of 1024 x 3840 int16, top detector half only) are not
what the recorder's reduction expects, in three ways that the receiver would have to handle before the
look-back tap. This script does them on the host:

  1. un-replaced JESD204B alignment characters are undone (rawlib.restore_jesd, with the dark as pedestal);
  2. columns are put in physical order (rawlib.LANE_ORDER inside each of the four lane reads,
     rawlib.CORE_ORDER for the core-loss block), so the stitched spectrum is the spectrum;
  3. hot pixels are set to their pedestal (found from the hit map: 6 or more hits and far above both the
     neighbouring pixels and the row x column expectation; and pixels that fire in the dark).

Stages (each caches its result under OUT/work):
  frames  per capture: complete frames of the top half, restored, in physical order -> work/frames_N.npy
          (int16 [frames, 512, 3840]); the dark capture gives pedestal.f32 and noise.f32
  hot     hit maps of all beam captures -> work/hot.npy
  reduce  lookback_py.reduce_ref.Reducer on every frame (dark subtraction, X-ray veto, BLR, threshold and
          cap, column sums, stitching) -> spectra.npy [frames, 3264] float32. The same per-pixel values are
          also summed over `classes` random, equal row classes per frame (classes.npy [frames, classes,
          3264]): any k classes of a frame are a random k/classes share of its electrons, which the study
          uses to add or remove real electrons in a window. The ADU-per-electron scales come from counting
          local maxima on the same frames. lane_analog_adu.npy keeps the lane's plain analog column sums
          (the reduction without zlp_threshold_adu), for comparison.

  count   electrons counted as local maxima, per stitched column -> counted.npy (for comparison only)

Writes OUT/spectra.npy, classes.npy, frames.json (capture, frame in burst, frame counter of every row),
prep.json (calibration, hot pixels, restored samples, vetoed pixels), plan/ (the reduction-only plan).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lookback_py.model import Geometry, load_config  # noqa: E402
from lookback_py.plan import build_plan, write_plan_txt  # noqa: E402
from lookback_py.reduce_ref import Reducer  # noqa: E402

CHUNK = 16


def load_rawlib(cfg: dict):
    path = Path(cfg["measured"]["rawlib_dir"])
    path = path if path.is_absolute() else (ROOT / path).resolve()
    sys.path.insert(0, str(path))
    import rawlib  # noqa: E402
    return rawlib


def physical(R, a: np.ndarray) -> np.ndarray:
    """Stored columns [..., 3840] -> the same layout with every block in physical column order."""
    out = np.empty_like(a)
    lane = a[..., :R.LANE].reshape(a.shape[:-1] + (4, 192))[..., R.LANE_ORDER]
    out[..., :R.LANE] = lane.reshape(a.shape[:-1] + (R.LANE,))
    out[..., R.LANE:] = a[..., R.CORE_ORDER]
    return out


def restored_frames(R, path: str, ped_stored: np.ndarray | None):
    """(complete top-half frames int16 [n, 512, 3840] in stored order after JESD restoration, their indices in
    the burst, restored samples, first frame counter). Without a pedestal the per-pixel median is used."""
    with h5py.File(path, "r") as f:
        a = f["/frames"][R.FIRST_FULL:128, :R.H, :]
        first = int(f["/frames"].attrs["first_frame"])
    ok = R.tile_ok(a).all(axis=(1, 2))
    idx = np.nonzero(ok)[0]
    a = a[idx]
    ped = np.median(a, axis=0).astype(np.float32) if ped_stored is None else ped_stored
    restored = 0
    for s in range(0, len(a), CHUNK):
        blk, changed = R.restore_jesd(a[s:s + CHUNK], ped, return_mask=True)
        a[s:s + CHUNK] = blk
        restored += int(changed.sum())
    return a, idx + R.FIRST_FULL, restored, first


def stage_frames(cfg, R, out: Path, only):
    m = cfg["measured"]
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    caps = R.find_captures(str((ROOT / m["raw_dir"]).resolve()))
    meta_path = work / "frames_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    dark_n = int(m["dark_capture"])
    if not (out / "pedestal.f32").exists():
        a, idx, restored, first = restored_frames(R, caps[dark_n], None)
        x = a.astype(np.float32)
        med = np.median(x, axis=0)
        sd = 1.4826 * np.median(np.abs(x - med[None]), axis=0) + 0.5
        keep = np.abs(x - med[None]) < 5.0 * sd[None]          # cosmic rays and what restoration left
        ped = (x * keep).sum(0) / keep.sum(0)
        rms = np.sqrt((((x - ped[None]) ** 2) * keep).sum(0) / keep.sum(0))
        fired = ((x - ped[None]) > float(cfg["trigger"]["reduction"]["core_threshold_adu"])).sum(0)
        np.save(work / "pedestal_stored.npy", ped.astype(np.float32))
        physical(R, ped.astype(np.float32)).tofile(out / "pedestal.f32")       # [512, 3840], physical order
        physical(R, rms.astype(np.float32)).tofile(out / "noise.f32")
        np.save(work / "dark_fired.npy", physical(R, fired.astype(np.int32)))
        meta[str(dark_n)] = {"frames": len(a), "restored": restored, "first_frame": first, "dark": True}
        print(f"dark capture {dark_n}: {len(a)} frames, {restored} samples restored, "
              f"median noise lane {np.median(rms[R.IMG, :R.LANE]):.2f} core {np.median(rms[R.IMG, R.LANE:]):.2f} ADU", flush=True)
    ped_stored = np.load(work / "pedestal_stored.npy")
    for n in m["beam_captures"]:
        if (only and n not in only) or (work / f"frames_{n}.npy").exists():
            continue
        a, idx, restored, first = restored_frames(R, caps[n], ped_stored)
        np.save(work / f"frames_{n}.npy", physical(R, a))
        meta[str(n)] = {"frames": len(a), "restored": restored, "first_frame": first, "index_in_burst": idx.tolist()}
        print(f"capture {n}: {len(a)} complete frames, {restored} samples restored", flush=True)
        meta_path.write_text(json.dumps(meta))
    meta_path.write_text(json.dumps(meta))


def residual(red: Reducer, frames: np.ndarray, ped: np.ndarray) -> np.ndarray:
    """Dark- and BLR-subtracted imaging rows of the top half, float32 [n, 480, 3840] (reduction steps 1 and 3)."""
    x = frames.astype(np.float32) - ped[None]
    return x[:, red.img_top[0]:red.img_top[1], :] - red._blr(x, red.blr_top)[:, None, :]


def stage_hot(cfg, R, out: Path):
    from scipy.stats import poisson
    m = cfg["measured"]
    work = out / "work"
    plan = base_plan(cfg)
    ped = np.fromfile(out / "pedestal.f32", dtype=np.float32).reshape(R.H, R.W)
    rms = np.fromfile(out / "noise.f32", dtype=np.float32).reshape(R.H, R.W)[R.IMG]
    red = Reducer(plan, full_height(ped, plan))
    thr = np.where(np.arange(R.W)[None, :] < R.LANE, 6.0 * rms, float(red.thr))
    hist = np.zeros((480, R.W), dtype=np.int64)
    frames_n = 0
    for n in m["beam_captures"]:
        a = np.load(work / f"frames_{n}.npy", mmap_mode="r")
        for s in range(0, len(a), CHUNK):
            hist += (residual(red, np.asarray(a[s:s + CHUNK]), ped) > thr[None]).sum(0)
        frames_n += len(a)
    np.save(work / "hit_map.npy", hist)
    hot = np.zeros(hist.shape, dtype=bool)
    for c0, c1 in [(r * 192, (r + 1) * 192) for r in range(4)] + [(R.LANE, R.W)]:   # each lane read, then the core block
        h = hist[:, c0:c1].astype(np.float64)
        rank1 = np.outer(h.sum(1), h.sum(0)) / max(h.sum(), 1.0)
        p = np.pad(h, 2, mode="reflect")
        nb = sum(p[2 + dr:2 + dr + h.shape[0], 2 + dc:2 + dc + h.shape[1]]
                 for dr in range(-2, 3) for dc in range(-2, 3) if dr or dc) / 24.0
        expect = np.maximum(np.maximum(nb, rank1), 1e-3)
        hot[:, c0:c1] = (h >= 6) & (poisson.sf(h - 1, expect) < 1e-7) & (h > 5.0 * expect)
    dark_fired = np.load(work / "dark_fired.npy")[R.IMG]
    hot |= dark_fired >= 3
    np.save(work / "hot.npy", hot)
    print(f"hot pixels: {int(hot.sum())} ({int(hot[:, :R.LANE].sum())} lane, {int(hot[:, R.LANE:].sum())} core; "
          f"{int((dark_fired >= 3).sum())} fire in the dark) from {frames_n} frames", flush=True)


def base_plan(cfg: dict) -> dict:
    """The reduction-only plan (no menu) for the measured geometry."""
    plan = build_plan(cfg)
    plan["reduction"]["adu_per_electron_core"] = float(cfg["detector"]["gain_core_adu"])
    plan["reduction"]["adu_per_electron_zlp"] = float(cfg["detector"]["gain_zlp_adu"])
    return plan


def full_height(top: np.ndarray, plan: dict) -> np.ndarray:
    """A top-half array [.., 512, 3840] padded with zeros to the full frame height."""
    h = plan["geometry"]["height"]
    out = np.zeros(top.shape[:-2] + (h, top.shape[-1]), dtype=top.dtype)
    out[..., :top.shape[-2], :] = top
    return out


def row_classes(rng, n_frames: int, rows: int, classes: int) -> np.ndarray:
    """[n_frames, rows] class of every imaging row: a fresh random split into equal classes per frame."""
    per = rows // classes
    base = np.repeat(np.arange(classes), per)
    return np.array([rng.permutation(base) for _ in range(n_frames)])


def stage_reduce(cfg, R, out: Path):
    m = cfg["measured"]
    work = out / "work"
    classes = int(m.get("row_classes", 20))
    plan = base_plan(cfg)
    ped = np.fromfile(out / "pedestal.f32", dtype=np.float32).reshape(R.H, R.W)
    rms = np.fromfile(out / "noise.f32", dtype=np.float32).reshape(R.H, R.W)[R.IMG]
    hot = np.load(work / "hot.npy")
    meta = json.loads((work / "frames_meta.json").read_text())
    ped_i16 = np.rint(ped).astype(np.int16)
    hot_full = np.zeros((R.H, R.W), dtype=bool)
    hot_full[R.IMG] = hot
    rng = np.random.default_rng(int(m.get("seed", 1)))
    zw = R.LANE

    # Pass 1: beam row profile (for the X-ray veto correction) and the ADU-per-electron scales.
    red = Reducer(plan, full_height(ped, plan))
    prof = np.zeros(480)
    adu_core = adu_lane = adu_lane_analog = 0.0
    ev_core = ev_lane = 0
    cal_frames = 0
    lane_rms = rms[:, :zw].reshape(480, 4, 192)
    for n in m["beam_captures"]:
        a = np.load(work / f"frames_{n}.npy", mmap_mode="r")
        for s in range(0, len(a), 4 * CHUNK):                    # a quarter of the frames is plenty
            fr = np.asarray(a[s:s + CHUNK]).copy()
            fr[:, hot_full] = ped_i16[hot_full]
            v = residual(red, fr, ped)
            core = v[:, :, zw:]
            kept = np.where(core > red.thr, np.minimum(core, red.cap), np.float32(0))
            prof += (core > red.thr).sum(axis=(0, 2))
            adu_core += float(kept.sum(dtype=np.float64))
            ev_core += int(R.local_maxima_core(core, float(m.get("count_threshold_adu", 22.0))).sum())
            lane = v[:, :, :zw].reshape(len(fr), 480, 4, 192)
            adu_lane_analog += float(lane.sum(dtype=np.float64))
            adu_lane += float((np.where(lane > red.zlp_thr, lane, 0) if red.zlp_thr > 0 else lane).sum(dtype=np.float64))
            ev_lane += int(R.local_maxima_lane(np.moveaxis(lane / lane_rms[None], 2, 1), 6.0).sum())
            cal_frames += len(fr)
    row_weight = (prof / prof.sum()).astype(np.float32)
    cal = {"frames": cal_frames, "core_events_per_frame": ev_core / cal_frames, "lane_events_per_frame": ev_lane / cal_frames,
           "adu_per_electron_core": adu_core / ev_core, "adu_per_electron_zlp": adu_lane / ev_lane,
           "adu_per_electron_zlp_analog": adu_lane_analog / ev_lane, "zlp_threshold_adu": float(red.zlp_thr),
           "note": "thresholded, capped core sum (analog lane sum) per local maximum; top detector half"}
    plan["reduction"]["adu_per_electron_core"] = cal["adu_per_electron_core"]
    if m.get("adu_per_electron_zlp"):   # a lane with too few electrons to calibrate on: take the scale as given
        cal["adu_per_electron_zlp_measured"] = cal["adu_per_electron_zlp"]
        cal["adu_per_electron_zlp"] = float(m["adu_per_electron_zlp"])
    plan["reduction"]["adu_per_electron_zlp"] = cal["adu_per_electron_zlp"]
    plan["calibration"] = cal
    print(f"calibration on {cal_frames} frames: core {cal['core_events_per_frame']:.1f} events/frame at "
          f"{cal['adu_per_electron_core']:.1f} ADU each; lane {cal['lane_events_per_frame']:.1f} events/frame at "
          f"{cal['adu_per_electron_zlp']:.1f} ADU each", flush=True)

    # Pass 2: the recorder's reduction, and the same values summed over random row classes.
    red = Reducer(plan, full_height(ped, plan), full_height_rows(row_weight, plan))
    spectra, class_spectra, rows, hot_px, worst, lane_analog = [], [], [], [], 0.0, []
    for n in m["beam_captures"]:
        a = np.load(work / f"frames_{n}.npy", mmap_mode="r")
        info = meta[str(n)]
        for s in range(0, len(a), CHUNK):
            fr = np.asarray(a[s:s + CHUNK]).copy()
            fr[:, hot_full] = ped_i16[hot_full]
            full = full_height(fr, plan)
            spec, _proj, _delta, hits = red.reduce(full)
            # the same arithmetic per pixel (reduce_ref.Reducer.column_sums_adu), kept by row
            x = full.astype(np.float32) - red.ped[None]
            veto_all = red.xray_veto(x)
            veto = veto_all[:, :480, :]
            v = x[:, red.img_top[0]:red.img_top[1], :] - red._blr(x, red.blr_top)[:, None, :]
            core = np.where(v[:, :, zw:] > red.thr, np.minimum(v[:, :, zw:], red.cap), np.float32(0))
            core[veto] = 0
            lane_analog.append(v[:, :, :zw].sum(axis=1, dtype=np.float64).reshape(len(fr), 4, 192).sum(axis=1))
            if red.zlp_thr > 0:
                v[:, :, :zw] = np.where(v[:, :, :zw] > red.zlp_thr, v[:, :, :zw], np.float32(0))
            v[:, :, zw:] = core
            dropped = (veto_all * red.row_weight[None, :, None].astype(np.float64)).sum(axis=1)
            cls = row_classes(rng, len(fr), 480, classes)
            by_class = np.zeros((len(fr), classes, R.W), dtype=np.float64)
            for i in range(len(fr)):
                order = np.argsort(cls[i], kind="stable")
                by_class[i] = v[i][order].reshape(classes, 480 // classes, R.W).sum(axis=1, dtype=np.float64)
            by_class[:, :, zw:] /= (1.0 - dropped)[:, None, :] * red.scale_core
            by_class[:, :, :zw] /= red.scale_zlp
            st = by_class[:, :, :zw].reshape(len(fr), classes, 4, 192).sum(axis=2)
            st = np.concatenate([st, by_class[:, :, zw:]], axis=2).astype(np.float32)
            worst = max(worst, float(np.abs(st.sum(axis=1) - spec).max()))
            spectra.append(spec)
            class_spectra.append(st)
            hot_px += hits.tolist()
            for i in range(len(fr)):
                j = info["index_in_burst"][s + i]
                rows.append({"capture": n, "frame_in_burst": j, "frame_counter": info["first_frame"] + j})
        print(f"capture {n}: {len(a)} frames reduced", flush=True)
    spectra = np.concatenate(spectra)
    np.save(out / "spectra.npy", spectra)
    np.save(out / "classes.npy", np.concatenate(class_spectra))
    np.save(out / "lane_analog_adu.npy", np.concatenate(lane_analog).astype(np.float32))   # the lane as the analog sum
    (out / "frames.json").write_text(json.dumps(rows))
    (out / "plan").mkdir(exist_ok=True)
    full_height(ped, plan).tofile(out / "plan" / "pedestal.f32")
    full_height_rows(row_weight, plan).tofile(out / "plan" / "row_weight.f32")
    (out / "plan" / "plan.json").write_text(json.dumps(plan, indent=1))
    write_plan_txt(plan, out / "plan" / "plan.txt")
    prep = {"frames": len(rows), "captures": m["beam_captures"], "dark_capture": m["dark_capture"], "calibration": cal,
            "row_classes": classes, "class_sum_max_abs_difference_electrons": worst,
            "hot_pixels": int(hot.sum()), "hot_pixels_lane": int(hot[:, :zw].sum()),
            "restored_samples_per_capture": {k: v["restored"] for k, v in meta.items()},
            "samples_per_capture_frame": R.H * R.W,
            "xray_hot_pixels_total": int(np.sum(hot_px)), "frames_with_xray_veto": int(np.count_nonzero(hot_px)),
            "electrons_per_frame": {"lane": float(spectra[:, :192].sum(1).mean()), "core": float(spectra[:, 192:].sum(1).mean())}}
    (out / "prep.json").write_text(json.dumps(prep, indent=1))
    print(json.dumps(prep, indent=1))


def stage_count(cfg, R, out: Path):
    """Electrons counted as local maxima (rawlib, the stempy criterion) per stitched column: counted.npy.
    Not part of the recorder's reduction; the study uses it to show what counting would change."""
    m = cfg["measured"]
    work = out / "work"
    plan = base_plan(cfg)
    ped = np.fromfile(out / "pedestal.f32", dtype=np.float32).reshape(R.H, R.W)
    rms = np.fromfile(out / "noise.f32", dtype=np.float32).reshape(R.H, R.W)[R.IMG]
    hot_full = np.zeros((R.H, R.W), dtype=bool)
    hot_full[R.IMG] = np.load(work / "hot.npy")
    ped_i16 = np.rint(ped).astype(np.int16)
    red = Reducer(plan, full_height(ped, plan))
    lane_rms = rms[:, :R.LANE].reshape(480, 4, 192)
    thr = float(m.get("count_threshold_adu", 22.0))
    counted = []
    for n in m["beam_captures"]:
        a = np.load(work / f"frames_{n}.npy", mmap_mode="r")
        for s in range(0, len(a), CHUNK):
            fr = np.asarray(a[s:s + CHUNK]).copy()
            fr[:, hot_full] = ped_i16[hot_full]
            v = residual(red, fr, ped)
            core = R.local_maxima_core(v[:, :, R.LANE:], thr).sum(axis=1)
            lane = v[:, :, :R.LANE].reshape(len(fr), 480, 4, 192)
            lane = R.local_maxima_lane(np.moveaxis(lane / lane_rms[None], 2, 1), 6.0).sum(axis=(1, 2))
            counted.append(np.concatenate([lane, core], axis=1).astype(np.float32))
        print(f"capture {n}: counted", flush=True)
    counted = np.concatenate(counted)
    np.save(out / "counted.npy", counted)
    print(f"counted electrons per frame: lane {counted[:, :192].sum(1).mean():.1f}, core {counted[:, 192:].sum(1).mean():.1f}")


def full_height_rows(row_weight: np.ndarray, plan: dict) -> np.ndarray:
    """Row weights of the top half's imaging rows, padded with zeros for the (empty) bottom half."""
    g = plan["geometry"]
    n = (g["imaging_top"][1] - g["imaging_top"][0]) + (g["imaging_bottom"][1] - g["imaging_bottom"][0])
    out = np.zeros(n, dtype=np.float32)
    out[:len(row_weight)] = row_weight
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all", choices=("frames", "hot", "reduce", "count", "all"))
    ap.add_argument("--captures", type=int, nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    assert Geometry.from_cfg(cfg).imaging_top == (32, 512), "measured frames: imaging rows 32..511 of the top half"
    R = load_rawlib(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.stage in ("frames", "all"):
        stage_frames(cfg, R, out, a.captures)
    if a.stage in ("hot", "all"):
        stage_hot(cfg, R, out)
    if a.stage in ("reduce", "all"):
        stage_reduce(cfg, R, out)
    if a.stage in ("count", "all"):
        stage_count(cfg, R, out)


if __name__ == "__main__":
    main()
