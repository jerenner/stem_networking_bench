"""READ-ONLY (igx-daq2 host python, numpy+h5py): why does the bad-pixel filter leave dots behind, and what would a lower threshold do?
usage: python3 bpf_unreplaced.py input_raw.h5 mask.h5 receiver_filtered.h5
'dot' = the dot_hunt definition: |raw - the pixel's own temporal median over the burst| > 64.
1. classifies every dot the receiver (threshold 64, radius 2) did NOT replace by cause
2. for thresholds 64 / 32 / 16 (CPU reference, same code as the receiver) shows pixels replaced, dots left, single-frame dots left,
   and how many 'dots' are NEW (a replaced pixel whose new value sits >64 from its own median = fixed-pattern mismatch)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bad_pixel_filter_ref as ref  # noqa: E402
import h5py  # noqa: E402

THRESH_DOT = 64


def load(path):
    with h5py.File(path, "r") as f:
        key = "frames" if "frames" in f else next(iter(f.keys()))
        return f[key][...]


def temporal_median(x):
    med = np.empty(x.shape[1:], dtype=np.int16)
    for r0 in range(0, x.shape[1], 64):
        med[r0:r0 + 64] = np.rint(np.median(x[:, r0:r0 + 64], axis=0)).astype(np.int16)
    return med


def dots_of(a, med):
    out = np.zeros(a.shape, dtype=bool)
    for f0 in range(0, a.shape[0], 16):
        out[f0:f0 + 16] = np.abs(a[f0:f0 + 16].astype(np.int32) - med[None].astype(np.int32)) > THRESH_DOT
    return out


def pct(n, d):
    return f"{100.0 * n / max(d, 1):.1f}%"


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    x = load(sys.argv[1])
    with h5py.File(sys.argv[2], "r") as f:
        mask = f["bad_pixel_candidates"][...].astype(bool)
    y64 = load(sys.argv[3])
    F, H, W = x.shape
    print(f"input {x.shape}; candidates {int(mask.sum())}", flush=True)
    med = temporal_median(x)
    dots = dots_of(x, med)
    n_dots = int(dots.sum())
    replaced = y64 != x
    print(f"\n== receiver (threshold 64, radius 2): {int(replaced.sum())} pixels replaced; dots before: {n_dots} ==")
    rep_dots = int((replaced & dots).sum())
    print(f"   replaced pixels that were dots (vs own median): {rep_dots} ({pct(rep_dots, int(replaced.sum()))} of replaced); "
          f"replaced pixels within 64 of their own median: {int((replaced & ~dots).sum())}")
    unrep = dots & ~replaced
    n_un = int(unrep.sum())
    print(f"   dots NOT replaced: {n_un} ({pct(n_un, n_dots)} of all dots). Cause (each dot counted once, in this order):")
    rows = np.arange(H)[None, :, None]
    in_ref_rows = (rows < 32) | (rows >= H - 32)
    pat = np.zeros(x.shape, dtype=bool)
    for f0 in range(0, F, 16):
        pat[f0:f0 + 16] = ((x[f0:f0 + 16].astype(np.int32) & 0xFFFF & 0x7F) == 0x7C)
    left = unrep.copy()

    def take(name, cond):
        nonlocal left
        n = int((left & cond).sum())
        left = left & ~cond
        print(f"     {name:<58s} {n:>9d}  {pct(n, n_un)}")
        return n
    take("pixel is not a candidate (not channel 3 / 7)", ~mask[None] | np.zeros_like(left))
    take("reference rows (rows 0-31 / 992-1023, never filtered)", np.broadcast_to(in_ref_rows, left.shape))
    take("value is not a 128k-4 pattern word", ~pat)
    y0, _ = ref.filter_frames(x, mask.astype(np.uint8), 0, 2, 32)
    would = y0 != x
    n_gate = take("pattern word, replaceable, but within 64 of its NEIGHBOUR median", would)
    take("pattern word but no valid neighbour / neighbour median equal", np.ones_like(left))
    if n_gate:
        print("   (the 'neighbour gate' group is what a lower threshold would catch)")
    del y0, would, pat, left
    print("\n== threshold sweep (CPU reference == receiver code) ==")
    print(f"   {'thr':>4} {'replaced':>10} {'dots left':>10} {'single-frame px':>16} {'pattern-word dots left':>23} {'NEW dots (replaced, >64 from own median)':>42}")
    for thr in (64, 32, 16):
        y, nrep = ref.filter_frames(x, mask.astype(np.uint8), thr, 2, 32)
        d_after = dots_of(y, med)
        per_pixel = d_after.sum(axis=0)
        single = int((per_pixel == 1).sum())
        changed = y != x
        new = int((d_after & changed).sum())
        patleft = 0
        for f0 in range(0, F, 16):
            patleft += int((d_after[f0:f0 + 16] & ((y[f0:f0 + 16].astype(np.int32) & 0xFFFF & 0x7F) == 0x7C)).sum())
        print(f"   {thr:>4} {nrep:>10} {int(d_after.sum()):>10} {single:>16} {patleft:>23} {new:>42}", flush=True)
        del y, d_after, changed
    print(f"   before: dots {n_dots}, single-frame px {int((dots.sum(axis=0) == 1).sum())}")


if __name__ == "__main__":
    main()
