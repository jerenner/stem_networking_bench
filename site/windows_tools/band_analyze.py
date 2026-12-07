"""READ-ONLY: why are some ADC channels (the 16-column band of each 64/128-column group) still bright after the bad-pixel filter?

Works on one RAW or raw_filtered burst (HDF5 /frames [F,1024,3840] int16, stored-row layout) and, optionally, a second burst
(e.g. the raw one) to compare. Everything is reported PER RTL ADC CHANNEL (0..7; CORE col = 16*ch + k inside each 128-col tile,
ZLP = its own 4-col split from make_bad_pixel_mask.channel_map), imaging rows (32..991) and reference/BLR rows (0..31, 992..1023) apart.
Per pixel "own median" = median over the burst frames (zero-filled 32x32 blocks = lost packets are ignored).
Reported per channel:
  1. noise: robust sigma (1.4826*MAD) and plain std of the per-pixel time series (median / 90th pct over pixels)
  2. outlier rate |raw-median|>T for T in (--thresh, 32, 16); share of the outliers that are quantized "dot" words (v&127==124, 0x7C)
     and share that are NOT (= other error types); sign of the jumps
  3. low-7-bit histogram of ALL samples (quantization / missing codes?) and of the non-pattern outliers (flat = noise, peak = signature)
  4. jump sizes (raw-median) of the pattern words vs powers of two (bit-11 / sign-bit hypothesis), imaging vs BLR rows
  5. per-column outlier rate: columns that stand out outside the candidate channels; spatial layout of the band
usage: python band_analyze.py burst.h5 [other_burst.h5] [--thresh 64]    (needs make_bad_pixel_mask.py next to it)"""
import argparse
import os
import sys

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("h5py is required")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bad_pixel_mask import channel_map  # noqa: E402

H, W, REF = 1024, 3840, 32
IMG = np.zeros(H, bool)
IMG[REF:H - REF] = True
PAT = 0x7C


def pct(a, p):
    return float(np.percentile(a, p)) if a.size else float("nan")


def analyse(path, thresh, chmap):
    print("=" * 84)
    print(path)
    with h5py.File(path, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        if ds.ndim != 3 or ds.shape[1:] != (H, W):
            print("!! unexpected dataset", ds.shape)
            return None
        st = ds.attrs.get("processing_stage")
        st = st.decode() if isinstance(st, bytes) else st
        bp = ds.attrs.get("bad_pixel_filter")
        bp = bp.decode() if isinstance(bp, bytes) else bp
        nf = ds.shape[0]
        print(f"frames {nf}  stage={st}  bad_pixel_filter attr={bp}")
        if nf < 8:
            print("!! too few frames")
            return None
        ths = (thresh, 32, 16)
        # accumulators: index = region(0 CORE,1 ZLP)*8+ch  and  rows (0 imaging, 1 BLR)
        NB = 16
        tot = np.zeros((2, NB))
        out = {t: np.zeros((2, NB)) for t in ths}
        out_pat = {t: np.zeros((2, NB)) for t in ths}
        out_up = np.zeros((2, NB))          # at 'thresh': upward jumps
        low7 = np.zeros((NB, 128))          # all imaging samples
        low7_np = np.zeros((NB, 128))       # non-pattern outliers (imaging) at 'thresh'
        low7_np32 = np.zeros((NB, 128))     # non-pattern outliers at 32
        pow2 = {r: np.zeros((NB, 14)) for r in (0, 1)}   # pattern-word jump classes: |d| near 2^k (k=6..11), up/down split, other
        sig_rob = np.zeros((H, W), np.float32)
        sig_std = np.zeros((H, W), np.float32)
        col_out = np.zeros(W)               # outliers>=32 in imaging rows, per column
        col_tot = np.zeros(W)
        miss_total = 0
        regidx = (np.arange(W) < 768).astype(np.int64)    # raw columns < 768 = ZLP
        for r0 in range(0, H, 64):
            x = ds[:, r0:r0 + 64, :].astype(np.int16)
            nr = x.shape[1]
            bz = (x.reshape(nf, nr // 32, 32, W // 32, 32) == 0).all(axis=(2, 4))
            miss = np.repeat(np.repeat(bz, 32, axis=1), 32, axis=2)
            miss_total += int(bz.sum())
            xm = np.ma.masked_array(x, mask=miss) if miss.any() else None
            med = np.ma.median(xm, axis=0) if xm is not None else np.median(x, axis=0)
            med = np.rint(np.ma.filled(med, 0)).astype(np.int16)
            d = x.astype(np.int32) - med[None].astype(np.int32)
            ad = np.abs(d)
            valid = ~miss
            xf = np.where(valid, d, 0).astype(np.float32)
            nv = np.maximum(valid.sum(axis=0), 1)
            mu = xf.sum(axis=0) / nv
            sig_std[r0:r0 + nr] = np.sqrt(np.maximum((xf ** 2).sum(axis=0) / nv - mu ** 2, 0))
            dm = np.ma.masked_array(ad, mask=miss) if miss.any() else ad
            mad = np.ma.median(dm, axis=0) if miss.any() else np.median(dm, axis=0)
            sig_rob[r0:r0 + nr] = 1.4826 * np.ma.filled(mad, 0)
            pat = (x & 0x7F) == PAT
            for rr in range(nr):
                row = r0 + rr
                rg = 0 if IMG[row] else 1
                ch = chmap[row].astype(np.int64)
                key = regidx * 8 + ch                                   # [W]
                v = valid[:, rr, :]                                     # [F,W]
                keyf = np.broadcast_to(key[None], v.shape)
                tot[rg] += np.bincount(keyf[v], minlength=NB)
                for t in ths:
                    o = (ad[:, rr, :] > t) & v
                    out[t][rg] += np.bincount(keyf[o], minlength=NB)
                    op = o & pat[:, rr, :]
                    out_pat[t][rg] += np.bincount(keyf[op], minlength=NB)
                    if t == thresh:
                        out_up[rg] += np.bincount(keyf[o & (d[:, rr, :] > 0)], minlength=NB)
                        if rg == 0:
                            onp = o & ~pat[:, rr, :]
                            kk = keyf[onp] * 128 + (x[:, rr, :][onp] & 127)
                            low7_np += np.bincount(kk, minlength=NB * 128).reshape(NB, 128)
                    if t == 32 and rg == 0:
                        onp = o & ~pat[:, rr, :]
                        kk = keyf[onp] * 128 + (x[:, rr, :][onp] & 127)
                        low7_np32 += np.bincount(kk, minlength=NB * 128).reshape(NB, 128)
                        col_out += o.sum(axis=0)
                        col_tot += v.sum(axis=0)
                if rg == 0:
                    kk = keyf[v] * 128 + (x[:, rr, :][v] & 127)
                    low7 += np.bincount(kk, minlength=NB * 128).reshape(NB, 128)
                # pattern-word jump classes at 'thresh'
                o = (ad[:, rr, :] > thresh) & v & pat[:, rr, :]
                if o.any():
                    dd = d[:, rr, :]
                    cls = np.full(dd.shape, 13, np.int64)               # 13 = other
                    for i, k in enumerate(range(6, 12)):
                        near = np.abs(np.abs(dd) - (1 << k)) <= 8
                        cls = np.where(near & (cls == 13), i * 2 + (dd < 0), cls)   # 2 per k: up(+), down(-)
                    pow2[rg] += np.bincount((keyf[o]) * 14 + cls[o], minlength=NB * 14).reshape(NB, 14)
            print(f"  rows {r0}-{r0 + nr - 1} done", flush=True)
    print(f"missing (all-zero 32x32) blocks: {miss_total}")
    names = [f"{'CORE' if g == 0 else 'ZLP '} ch{c}" for g in (0, 1) for c in range(8)]
    ref = {"tot": tot, "out": out, "out_pat": out_pat, "names": names, "ths": ths}

    for rg, label in ((0, "IMAGING rows 32..991"), (1, "REFERENCE/BLR rows 0..31, 992..1023")):
        print("-" * 84)
        print(f"[{label}]   outlier rate per sample (and share that are quantized 0x7C words)")
        hdr = f"  {'channel':9s} {'samples':>12s}"
        for t in ths:
            hdr += f" {'>' + str(t):>9s} {'pat%':>5s}"
        hdr += f" {'up%':>5s}"
        print(hdr)
        for i in (list(range(8)) + list(range(8, 16))):
            if tot[rg, i] == 0:
                continue
            line = f"  {names[i]:9s} {int(tot[rg, i]):12d}"
            for t in ths:
                n = out[t][rg, i]
                line += f" {n / tot[rg, i]:9.2e} {100 * out_pat[t][rg, i] / max(n, 1):5.1f}"
            line += f" {100 * out_up[rg, i] / max(out[thresh][rg, i], 1):5.1f}"
            print(line)

    print("-" * 84)
    print("[NOISE of the per-pixel time series, imaging rows]  sigma_robust = 1.4826*MAD, std = plain std (tails included)")
    print(f"  {'channel':9s} {'rob med':>8s} {'rob p90':>8s} {'std med':>8s} {'std p90':>8s}  {'std/rob':>7s}")
    for g in (0, 1):
        cols = np.arange(W)[(np.arange(W) < 768) == bool(g)]
        sub = chmap[REF:H - REF][:, cols]
        for c in range(8):
            m = sub == c
            if not m.any():
                continue
            a = sig_rob[REF:H - REF][:, cols][m]
            b = sig_std[REF:H - REF][:, cols][m]
            print(f"  {'CORE' if g == 0 else 'ZLP '} ch{c}  {pct(a, 50):8.2f} {pct(a, 90):8.2f} {pct(b, 50):8.2f} {pct(b, 90):8.2f}  {pct(b, 50) / max(pct(a, 50), 1e-6):7.2f}")

    print("-" * 84)
    print("[LOW 7 BITS of all imaging samples]  uniform = 0.78% per code. Shown: share of code 0x7C (124) and the two most/least common codes")
    for i in range(16):
        s = low7[i].sum()
        if s == 0:
            continue
        p = low7[i] / s
        order = np.argsort(-p)
        print(f"  {names[i]:9s} 0x7C: {100 * p[PAT]:.3f}%   max code {int(order[0])}: {100 * p[order[0]]:.3f}%   min code {int(order[-1])}: {100 * p[order[-1]]:.3f}%   "
              f"max/min {p[order[0]] / max(p[order[-1]], 1e-12):.2f}")
    print("[LOW 7 BITS of NON-pattern outliers]  flat (max/mean ~1) = ordinary noise; a peak = another digital signature")
    for lab, arr in (("> %d" % thresh, low7_np), ("> 32", low7_np32)):
        for i in range(16):
            s = arr[i].sum()
            if s < 200:
                continue
            p = arr[i] / s
            order = np.argsort(-p)
            tops = ", ".join(f"{int(k)}:{100 * p[k]:.1f}%" for k in order[:5])
            print(f"  {lab:5s} {names[i]:9s} n={int(s):8d}  max/mean {p.max() * 128:.2f}  top codes {tops}")

    print("-" * 84)
    print("[JUMP SIZE of the quantized (0x7C) outliers at thresh]  classes: |raw-median| within 8 of 2^k; 'other' = anything else")
    for rg, label in ((0, "imaging"), (1, "BLR rows")):
        print(f"  rows: {label}")
        for i in (3, 7, 11, 15) if rg == 0 else (3, 7, 0, 1, 2, 4, 5, 6):
            row = pow2[rg][i]
            if row.sum() == 0:
                continue
            parts = []
            for j, k in enumerate(range(6, 12)):
                if row[2 * j] + row[2 * j + 1]:
                    parts.append(f"2^{k}: +{int(row[2 * j])}/-{int(row[2 * j + 1])}")
            parts.append(f"other {int(row[13])}")
            print(f"    {names[i]:9s} n={int(row.sum()):8d}  " + "  ".join(parts))

    print("-" * 84)
    print("[PER-COLUMN outlier rate (>32, imaging rows)]  by channel; then the worst columns")
    rate = col_out / np.maximum(col_tot, 1)
    chcol = chmap[REF + 5]                                    # channel of every column (imaging row)
    for g in (0, 1):
        cols = np.arange(W)[(np.arange(W) < 768) == bool(g)]
        for c in range(8):
            cc = cols[chcol[cols] == c]
            if cc.size:
                print(f"  {'CORE' if g == 0 else 'ZLP '} ch{c}: columns {cc.size:4d}  mean {rate[cc].mean():.2e}  p10 {pct(rate[cc], 10):.2e}  p90 {pct(rate[cc], 90):.2e}  max {rate[cc].max():.2e}")
    worst = np.argsort(-rate)[:20]
    print("  worst 20 columns (raw col: rate, channel):", ", ".join(f"{int(c)}:{rate[c]:.1e}/ch{int(chcol[c])}" for c in worst))
    core = np.arange(768, W)
    print("  CORE rate by (col%128)//16 inside the 128-col tile (should equal the channel table above):",
          " ".join(f"{rate[core[((core - 768) % 128) // 16 == k]].mean():.1e}" for k in range(8)))
    return ref


def compare(a, b):
    print("=" * 84)
    print("COMPARISON file1 vs file2: outlier rate (imaging rows, >%d) per channel, and ratio file1/file2" % a["ths"][0])
    for i in range(16):
        ta, tb = a["tot"][0, i], b["tot"][0, i]
        if ta == 0 or tb == 0:
            continue
        ra, rb = a["out"][a["ths"][0]][0, i] / ta, b["out"][b["ths"][0]][0, i] / tb
        print(f"  {a['names'][i]:9s} {ra:.2e}  {rb:.2e}  ratio {ra / max(rb, 1e-12):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--thresh", type=int, default=64)
    a = ap.parse_args()
    chmap = channel_map()
    refs = [analyse(p, a.thresh, chmap) for p in a.files]
    if len(refs) == 2 and all(refs):
        compare(*refs)


if __name__ == "__main__":
    main()
