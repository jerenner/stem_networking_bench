"""READ-ONLY dot ("bit error") finder for RAW receiver bursts (HDF5 /frames [F,1024,3840], int16, 12-bit two's complement).

Same idea as BitError.pdf, without needing a dark file: the dark estimate of every pixel is its MEDIAN over the frames of the burst.
A "dot" = a pixel whose raw value differs from its median by more than --thresh (default 64) in a frame. For each burst this prints:
  * how many dots, how many pixels have exactly one dot ("single-frame events", the PDF's non-blinkers) vs repeated ones
  * top half (rows < 512) vs bottom half, per 128-column band (tile/link groups), per frame
  * the RAW values of the dots (most common) and the fraction that are multiples of 128 (random values give 1/128 = 0.8%)
  * which bits differ between the dot's raw 12-bit word and the pixel's median word (XOR histogram, 0->1 vs 1->0, single-bit fraction)
Missing data is ignored: a 32x32 block that is exactly zero in a frame is a lost packet (zero-filled), not a dot.
CAVEAT: use beam-off / dark-like bursts. Real electron events are also single-frame outliers; a real event is usually not on a multiple of
128 and has a smooth analog shape, a bit error is an isolated word with a bit-pattern difference.
usage: python dot_hunt.py burst.h5 [more.h5] [--thresh 64] [--csv dots.csv] [--max-csv 200000]"""
import argparse
import sys

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("h5py is required")

H, W, HALF = 1024, 3840, 512


def top(counter_items, n=10, fmt="{}: {}"):
    return ", ".join(fmt.format(k, v) for k, v in counter_items[:n]) or "none"


def analyse(path, thresh, csv, max_csv):
    print("=" * 78)
    print(path)
    with h5py.File(path, "r") as f:
        key = "frames" if "frames" in f else next(iter(f.keys()))
        ds = f[key]
        if ds.ndim != 3 or ds.shape[1:] != (H, W) or ds.dtype.kind not in "iu":
            print("!! unexpected dataset", ds.shape, ds.dtype, "(needs a RAW integer burst)")
            return
        stage = ds.attrs.get("processing_stage")
        stage = stage.decode() if isinstance(stage, bytes) else stage
        if stage not in (None, "raw", "raw_filtered"):
            print(f"!! processing_stage={stage}: this tool is for RAW (or raw_filtered) bursts")
            return
        x = ds[...]
    x = x.view(np.int16) if x.dtype.itemsize == 2 and x.dtype != np.int16 else x.astype(np.int16, copy=False)
    nf = x.shape[0]
    print(f"frames: {nf}  shape {x.shape}  value range {int(x.min())}..{int(x.max())}")
    if nf < 8:
        print("!! too few frames for a median")
        return
    # zero-filled (missing) 32x32 blocks per frame
    blocks_zero = (x.reshape(nf, H // 32, 32, W // 32, 32) == 0).all(axis=(2, 4))        # [F,32,120]
    missing_frac = blocks_zero.mean()
    print(f"missing (all-zero 32x32) blocks: {blocks_zero.sum()} of {blocks_zero.size} ({100 * missing_frac:.2f}%)")
    missing = np.repeat(np.repeat(blocks_zero, 32, axis=1), 32, axis=2)                    # [F,H,W]
    xm = np.ma.masked_array(x, mask=missing) if missing.any() else None
    med = np.empty((H, W), dtype=np.int16)
    for r0 in range(0, H, 128):
        band = xm[:, r0:r0 + 128] if xm is not None else x[:, r0:r0 + 128]
        m = np.ma.median(band, axis=0) if xm is not None else np.median(band, axis=0)
        med[r0:r0 + 128] = np.rint(np.ma.filled(m, 0)).astype(np.int16)
    delta = x.astype(np.int32) - med[None].astype(np.int32)
    dots = (np.abs(delta) > thresh) & ~missing
    n_dots = int(dots.sum())
    per_pixel = dots.sum(axis=0)
    single = per_pixel == 1
    print(f"dots (|raw - median| > {thresh}): {n_dots}  ({n_dots / (nf * H * W):.3g} per sample); "
          f"pixels with exactly 1 dot: {int(single.sum())}, with 2-4: {int(((per_pixel >= 2) & (per_pixel <= 4)).sum())}, "
          f"with >4 (blinkers/hot): {int((per_pixel > 4).sum())}")
    if n_dots == 0:
        print("no dots above threshold")
        return
    fr, rr, cc = np.nonzero(dots & single[None])
    print(f"single-frame events: {len(fr)}")
    if len(fr) == 0:
        return
    raw = x[fr, rr, cc].astype(np.int32)
    medv = med[rr, cc].astype(np.int32)
    dv = raw - medv
    print(f"  top half (rows<{HALF}): {int((rr < HALF).sum())}   bottom half: {int((rr >= HALF).sum())}")
    bands = {}
    for c in cc // 128:
        bands[int(c)] = bands.get(int(c), 0) + 1
    print("  per 128-column band (band: n; band 0-5 = ZLP cols 0-767, 6+ = CORE links):", top(sorted(bands.items(), key=lambda kv: -kv[1]), 12))
    frames_hist = np.bincount(fr, minlength=nf)
    print("  frames with most events:", top([(int(i), int(frames_hist[i])) for i in np.argsort(-frames_hist)[:8]], 8),
          f"| frames with none: {int((frames_hist == 0).sum())} of {nf}")
    vals, counts = np.unique(raw, return_counts=True)
    order = np.argsort(-counts)
    print("  most common RAW values:", top([(int(vals[i]), int(counts[i])) for i in order], 14))
    mult128 = float(((raw & 127) == 0).mean())
    print(f"  raw multiple of 128: {100 * mult128:.1f}% (random expectation 0.8%);  multiple of 64: {100 * float(((raw & 63) == 0).mean()):.1f}%")
    dvals, dcounts = np.unique(dv, return_counts=True)
    dorder = np.argsort(-dcounts)
    print("  most common (raw - median):", top([(int(dvals[i]), int(dcounts[i])) for i in dorder], 12))
    ad = np.abs(dv)
    near_pow2 = np.zeros(len(ad), dtype=bool)
    for p in (64, 128, 256, 512, 1024, 2048):
        near_pow2 |= np.abs(ad - p) <= 3
    print(f"  |raw - median| within 3 of a power of two (64..2048): {100 * float(near_pow2.mean()):.1f}% "
          "(a flipped HIGH bit jumps by 2^k; the low bits are blurred by the pixel noise)")
    xor = ((raw & 0xFFF) ^ (medv & 0xFFF))
    pop = np.array([bin(v).count("1") for v in range(4096)])[xor]
    print(f"  12-bit XOR vs median (low bits are noisy, trust bits >= 6): single-bit {100 * float((pop == 1).mean()):.1f}%, two-bit {100 * float((pop == 2).mean()):.1f}%, >2 bits {100 * float((pop > 2).mean()):.1f}%")
    rows_ = []
    for b in range(12):
        flipped = (xor >> b) & 1 == 1
        up = int((flipped & (((raw >> b) & 1) == 1)).sum())
        rows_.append(f"bit {b}: {int(flipped.sum())} (0->1 {up}, 1->0 {int(flipped.sum()) - up})")
    print("  bit flips:", "; ".join(rows_))
    nx = len(fr)
    # neighbours: is the dot isolated in space (single word) or part of a cluster in the same frame?
    isolated = 0
    sample_idx = np.linspace(0, nx - 1, min(nx, 20000)).astype(int)
    for i in sample_idx:
        r, c, f_ = rr[i], cc[i], fr[i]
        win = dots[f_, max(0, r - 2):r + 3, max(0, c - 2):c + 3]
        isolated += int(win.sum() == 1)
    print(f"  spatially isolated (no other dot in the 5x5 around it, same frame; sample of {len(sample_idx)}): "
          f"{100 * isolated / len(sample_idx):.1f}%")
    if csv is not None:
        keep = min(nx, max_csv)
        csv.write("# " + path + "\n")
        for i in range(keep):
            csv.write(f"{fr[i]},{rr[i]},{cc[i]},{raw[i]},{medv[i]},{dv[i]},{xor[i]:03x}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--thresh", type=int, default=64)
    ap.add_argument("--csv")
    ap.add_argument("--max-csv", type=int, default=200000)
    a = ap.parse_args()
    out = open(a.csv, "w") if a.csv else None
    if out:
        out.write("frame,row,col,raw,median,delta,xor12hex\n")
    for p in a.files:
        analyse(p, a.thresh, out, a.max_csv)
    if out:
        out.close()


if __name__ == "__main__":
    main()
