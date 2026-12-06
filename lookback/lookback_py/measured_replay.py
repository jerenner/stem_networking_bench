"""Measured frames through the CUDA recorder: build a replay run, and check the recorder against NumPy.

    # where the study ran (needs DATA/spectra.npy): the plan and the frame schedule
    python -I lookback_py/measured_replay.py plan --config configs/measured_lmto.json --data data/measured/lmto
            --menu configs/menus/measured_replay.json --out RUN --segments quiet:1536,switch:512,quiet:512
    # where the recorder runs (needs DATA/work/frames_N.npy, hot.npy and RUN): the frames file
    python lookback_py/measured_replay.py frames --data DATA --out RUN
    # then: run_ref.py --run RUN; lookback_bench --plan RUN/plan --frames-file RUN/frames.u16 --dump GPU/dump
    #       --capture-dir GPU/captures --engine both; and
    python lookback_py/measured_replay.py check --run RUN --gpu GPU

A run is a sequence of measured frames as the receiver would hand them to the look-back tap after the
three corrections of measured_prep.py (JESD characters undone, columns in physical order, hot pixels at
their pedestal): full 1024 x 3840 frames, uint16 = stored int16 + 2048, the bottom half zero. Segments
name a group of bursts (quiet = measured.quiet_captures, switch = measured.switch_captures) and a number
of frames, drawn at random from that group. `check` uses evaluate.parity: spectra bit for bit, window sums,
triggers, capture windows, and the captured raw frames against the source file.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OFFSET = 2048  # 12-bit two's complement samples -> unsigned


def cmd_plan(a):
    from lookback_py.measured_study import make_plan
    from lookback_py.model import load_config
    cfg = load_config(a.config)
    m = cfg["measured"]
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    spectra = np.load(data / "spectra.npy")
    rows = json.loads((data / "frames.json").read_text())
    cap = np.array([r["capture"] for r in rows])
    within = np.zeros(len(rows), dtype=np.int64)            # index of the frame inside its capture's frames_N.npy
    for c in np.unique(cap):
        within[cap == c] = np.arange(int((cap == c).sum()))
    groups = {"quiet": m.get("quiet_captures", m["beam_captures"]), "switch": m.get("switch_captures", [])}
    pool = np.nonzero(np.isin(cap, groups["quiet"]))[0]
    prep_plan = json.loads((data / "plan" / "plan.json").read_text())
    plan, _pred = make_plan(cfg, json.loads(Path(a.menu).read_text()), spectra[pool].mean(0), prep_plan, out)
    g = plan["geometry"]
    ped = np.fromfile(data / "plan" / "pedestal.f32", dtype=np.float32).reshape(g["height"], g["width"])
    ped[:g["half_rows"]] += np.float32(OFFSET)             # the bottom half of the frames is zero, and so is its pedestal
    ped.tofile(out / "plan" / "pedestal.f32")
    (out / "plan" / "row_weight.f32").write_bytes((data / "plan" / "row_weight.f32").read_bytes())
    rng = np.random.default_rng(a.seed)
    schedule, segments, start = [], [], 0
    for seg in a.segments.split(","):
        name, n = seg.split(":")
        idx = np.nonzero(np.isin(cap, groups[name]))[0]
        pick = idx[rng.integers(0, len(idx), size=int(n))]
        schedule += [[int(cap[i]), int(within[i]), int(i)] for i in pick]
        segments.append({"group": name, "captures": groups[name], "start": start, "frames": int(n)})
        start += int(n)
    truth = {"frames": len(schedule), "height": g["height"], "width": g["width"], "offset": OFFSET,
             "dataset": cfg["name"], "segments": segments, "schedule": schedule}
    (out / "truth.json").write_text(json.dumps(truth))
    print(f"{out}: plan with {len(plan['statistics'])} statistics, {len(schedule)} frames in {len(segments)} segments")


def cmd_frames(a):
    data, out = Path(a.data), Path(a.out)
    truth = json.loads((out / "truth.json").read_text())
    h, w = truth["height"], truth["width"]
    hot = np.load(data / "work" / "hot.npy")                 # [480, w], imaging rows 32..511
    ped = np.fromfile(data / "pedestal.f32", dtype=np.float32).reshape(-1, w)
    ped_i16 = np.rint(ped).astype(np.int16)
    hot_full = np.zeros(ped.shape, dtype=bool)
    hot_full[32:512] = hot
    caps = {}
    with open(out / "frames.u16", "wb") as f:
        for s in range(0, truth["frames"], 64):
            part = truth["schedule"][s:s + 64]
            blk = np.zeros((len(part), h, w), dtype=np.uint16)
            for i, (c, k, _row) in enumerate(part):
                if c not in caps:
                    caps[c] = np.load(data / "work" / f"frames_{c}.npy", mmap_mode="r")
                fr = np.array(caps[c][k])
                fr[hot_full] = ped_i16[hot_full]
                blk[i, :fr.shape[0]] = (fr.astype(np.int32) + truth["offset"]).astype(np.uint16)
            blk.tofile(f)
    print(f"{out}/frames.u16: {truth['frames']} frames, {truth['frames'] * h * w * 2 / 1e9:.1f} GB")


def cmd_check(a):
    from lookback_py.evaluate import load_results, parity
    from lookback_py.plan import load_plan
    run, gpu_dir = Path(a.run), Path(a.gpu)
    plan, _, _ = load_plan(run / "plan")
    truth = json.loads((run / "truth.json").read_text())
    ncol, k = plan["spectrum"]["columns"], len(plan["projections"])
    ref = load_results(run / "ref", ncol, k)
    ref_caps = json.loads((run / "ref" / "captures.json").read_text())
    gpu = load_results(gpu_dir / "dump", ncol, k)
    gpu_caps = json.loads((gpu_dir / "captures" / "captures.json").read_text())
    res = parity(plan, ref, gpu, ref_caps, gpu_caps, run, gpu_dir / "captures", truth)
    res["segments"] = truth["segments"]
    res["triggers"] = [{k2: t[k2] for k2 in ("frame", "statistic", "rule", "direction", "onset_estimate")} for t in gpu["triggers"]]
    res["capture_windows"] = [[c["start"], c["end"]] for c in gpu_caps]
    res["electrons_per_frame"] = float(gpu["spectra"].sum(1).mean())
    (gpu_dir / "parity.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    ok = (res["spectra_mismatches"] == 0 and res["triggers_identical"] and res["capture_windows_identical"]
          and all(c.get("raw_frames_identical", True) for c in res["captures"]))
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--menu", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--segments", required=True, help="GROUP:FRAMES,... with GROUP quiet or switch")
    p.add_argument("--seed", type=int, default=1)
    p = sub.add_parser("frames")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("check")
    p.add_argument("--run", required=True)
    p.add_argument("--gpu", required=True)
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "frames": cmd_frames, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
