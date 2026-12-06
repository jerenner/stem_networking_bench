"""Run the Python reference (reduction + trigger + captures) over a simulated run.

Usage:
    python lookback_py/run_ref.py --run RUN_DIR [--plan RUN_DIR/plan] [--out RUN_DIR/ref] [--workers 8]

Writes into OUT:
    spectra.f32    stitched spectra [frames, columns] float32 (electron-equivalents)
    proj.f64       projections [frames, K] float64
    delta.f64      per-frame ZLP centroid used for alignment (eV)
    hot.u32        X-ray hot pixels per frame
    triggers.json  every trigger, in order
    captures.json  capture windows (inclusive frame ranges) with their triggers
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lookback_py.plan import load_plan  # noqa: E402
from lookback_py.reduce_ref import Reducer  # noqa: E402
from lookback_py.trigger_ref import run_trigger  # noqa: E402

_W: dict = {}


def _init(plan_dir: str, frames_path: str, shape: tuple):
    plan, ped, row_weight = load_plan(plan_dir)
    _W["red"] = Reducer(plan, ped, row_weight)
    _W["frames"] = np.memmap(frames_path, dtype=np.uint16, mode="r", shape=shape)


def _work(rng):
    s, e = rng
    return (s,) + _W["red"].reduce(np.asarray(_W["frames"][s:e]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--from-spectra", action="store_true",
                    help="reuse OUT/spectra.f32 and only redo projections, triggers and captures")
    args = ap.parse_args(argv)
    run = Path(args.run)
    plan_dir = Path(args.plan) if args.plan else run / "plan"
    out = Path(args.out) if args.out else run / "ref"
    out.mkdir(parents=True, exist_ok=True)
    plan, _, _ = load_plan(plan_dir)
    truth = json.loads((run / "truth.json").read_text())
    n = min(args.frames or truth["frames"], truth["frames"])
    shape = (truth["frames"], truth["height"], truth["width"])
    k = len(plan["projections"])
    ncol = plan["spectrum"]["columns"]

    spectra = np.zeros((n, ncol), dtype=np.float32)
    proj = np.zeros((n, k), dtype=np.float64)
    delta = np.zeros(n, dtype=np.float64)
    hot = np.zeros(n, dtype=np.int64)
    t0 = time.time()
    if args.from_spectra:
        plan_, ped, row_weight = load_plan(plan_dir)
        spectra[:] = np.fromfile(out / "spectra.f32", dtype=np.float32).reshape(-1, ncol)[:n]
        hot[:] = np.fromfile(out / "hot.u32", dtype=np.uint32)[:n]
        red = Reducer(plan_, ped, row_weight)
        for s in range(0, n, 256):
            proj[s:s + 256], delta[s:s + 256] = red.project(spectra[s:s + 256])
    else:
        ranges = [(s, min(s + args.chunk, n)) for s in range(0, n, args.chunk)]
        ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        with ctx.Pool(args.workers, initializer=_init, initargs=(str(plan_dir), str(run / "frames.u16"), shape)) as pool:
            for s, sp, pr, de, ho in pool.imap_unordered(_work, ranges):
                spectra[s:s + sp.shape[0]] = sp
                proj[s:s + pr.shape[0]] = pr
                delta[s:s + de.shape[0]] = de
                hot[s:s + ho.shape[0]] = ho
    t_red = time.time() - t0
    spectra.tofile(out / "spectra.f32")
    proj.tofile(out / "proj.f64")
    delta.tofile(out / "delta.f64")
    hot.astype(np.uint32).tofile(out / "hot.u32")

    t1 = time.time()
    triggers, captures = run_trigger(plan, proj)
    t_trig = time.time() - t1
    (out / "triggers.json").write_text(json.dumps(triggers, indent=1))
    (out / "captures.json").write_text(json.dumps(
        [{"index": c.index, "start": c.start, "end": c.end, "triggers": c.triggers} for c in captures], indent=1))
    print(f"reduced {n} frames in {t_red:.1f} s ({n / t_red:.0f} frames/s, {args.workers} workers); "
          f"trigger engine {1e6 * t_trig / n:.1f} us/frame; {int(hot.sum())} hot pixels in {int((hot > 0).sum())} frames")
    for t in triggers:
        print(f"  trigger frame {t['frame']:5d} {t['statistic']:18s} {t['rule']:5s} dir {t['direction']:+d} "
              f"onset~{t['onset_estimate']:5d} z {t['z']:+8.2f}")
    for c in captures:
        print(f"  capture {c.index}: frames {c.start}..{c.end} ({c.end - c.start + 1} frames, {len(c.triggers)} triggers)")


if __name__ == "__main__":
    main()
