"""READ-ONLY: what are the samples that are STILL bright on CORE channels 3/7 after the bad-pixel filter v2 (zeroed samples excluded)?
Input: a FLOAT dark_subtracted burst + the dark frame that was subtracted (raw ~= value + dark, so the low 7 bits of the raw word can be
reconstructed). Imaging rows only. For |value| > T (default 64), value != 0, on CORE channels 3 and 7 (others as control) it prints:
  counts, sign, value percentiles | position inside the 128-col tile (col%128): which columns carry them | top rows | frames
  | reconstructed raw low-7-bit histogram (is it the 0x7C family?) | share that have another outlier in the same column within +-2 rows
usage: python zero_residual.py burst.h5 dark.h5 [--thresh 64]"""
import argparse
import os
import sys

import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bad_pixel_mask import channel_map  # noqa: E402

H, W, REF = 1024, 3840, 32


def load_dark(path):
    with h5py.File(path, "r") as f:
        key = "processed" if "processed" in f else next(iter(f.keys()))
        d = np.asarray(f[key]).astype(np.float64)
    if d.ndim == 3:
        d = d.mean(axis=0)
    assert d.shape == (H, W), d.shape
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("burst"); ap.add_argument("dark"); ap.add_argument("--thresh", type=float, default=64.0)
    a = ap.parse_args()
    chmap = channel_map()
    dark = load_dark(a.dark)
    print("burst", a.burst, "\ndark ", a.dark)
    rec = {c: {"col": [], "row": [], "frame": [], "val": [], "low7": [], "pair": []} for c in ("ch3", "ch7", "other")}
    totals = {c: 0 for c in rec}
    with h5py.File(a.burst, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        nf = ds.shape[0]
        st = ds.attrs.get("processing_stage"); st = st.decode() if isinstance(st, bytes) else st
        print(f"frames {nf} stage {st}")
        for r0 in range(REF, H - REF, 64):
            r1 = min(r0 + 64, H - REF)
            x = ds[:, r0:r1, :].astype(np.float32)               # [F,R,W]
            big = (np.abs(x) > a.thresh) & (x != 0)
            big[:, :, :768] = False                               # CORE only
            ch = chmap[r0:r1][None, :, :]                          # [1,R,W]
            for name, sel in (("ch3", ch == 3), ("ch7", ch == 7), ("other", (ch != 3) & (ch != 7))):
                m = big & sel
                fi, ri, ci = np.nonzero(m)
                if fi.size == 0:
                    continue
                totals[name] += int(fi.size)
                v = x[fi, ri, ci]
                raw = np.rint(v.astype(np.float64) + dark[r0 + ri, ci]).astype(np.int64)
                # another outlier within +-2 rows, same frame/column
                pair = np.zeros(fi.size, bool)
                for d in (-2, -1, 1, 2):
                    rr = ri + d
                    ok = (rr >= 0) & (rr < big.shape[1])
                    pair[ok] |= big[fi[ok], rr[ok], ci[ok]]
                R = rec[name]
                R["col"].append(ci); R["row"].append(ri + r0); R["frame"].append(fi); R["val"].append(v)
                R["low7"].append(raw & 127); R["pair"].append(pair)
            print(f"  rows {r0}-{r1 - 1} done", flush=True)
    for name in ("ch3", "ch7", "other"):
        R = rec[name]
        print("=" * 84)
        print(f"CORE {name}: {totals[name]} samples with |v|>{a.thresh:g} (nonzero), imaging rows, {nf} frames")
        if not totals[name]:
            continue
        col = np.concatenate(R["col"]); row = np.concatenate(R["row"]); fr = np.concatenate(R["frame"])
        val = np.concatenate(R["val"]); low7 = np.concatenate(R["low7"]); pair = np.concatenate(R["pair"])
        print(f"  sign: {100 * (val > 0).mean():.1f}% positive; value percentiles 10/50/90/99: " + " ".join(f"{np.percentile(val, p):.0f}" for p in (10, 50, 90, 99)))
        pos = (col - 768) % 128
        pc = np.bincount(pos, minlength=128)
        top = np.argsort(-pc)[:8]
        print("  position in the 128-col tile (col%128), top 8: " + ", ".join(f"{int(p)}:{int(pc[p])}" for p in top) + f"   | distinct columns {len(np.unique(col))}")
        uc, cc = np.unique(col, return_counts=True)
        o = np.argsort(-cc)[:8]
        print("  worst columns: " + ", ".join(f"{int(uc[i])}:{int(cc[i])}" for i in o))
        ur, rc = np.unique(row, return_counts=True)
        o = np.argsort(-rc)[:6]
        print("  top rows: " + ", ".join(f"{int(ur[i])}:{int(rc[i])}" for i in o) + f"   | distinct rows {len(ur)}")
        fc = np.bincount(fr, minlength=nf)
        o = np.argsort(-fc)[:6]
        print("  top frames: " + ", ".join(f"{int(i)}:{int(fc[i])}" for i in o) + f"   | frames with none {int((fc == 0).sum())}")
        lc = np.bincount(low7, minlength=128)
        o = np.argsort(-lc)[:6]
        print("  reconstructed raw low 7 bits, top: " + ", ".join(f"{int(i)}:{100 * lc[i] / lc.sum():.1f}%" for i in o) + f"   | share == 124 (0x7C): {100 * lc[124] / lc.sum():.1f}%  (uniform = 0.8%)")
        print(f"  share with another outlier in the same frame/column within +-2 rows: {100 * pair.mean():.1f}%")


if __name__ == "__main__":
    main()
