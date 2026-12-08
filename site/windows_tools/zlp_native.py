"""READ-ONLY (runs on igx-daq2): per-frame analysis of the ZLP block (receiver columns 0..767 = 4 read passes of 192) of a few bursts,
at native row resolution and with 4-row binning, to compare mean-image S/N with hit counting.

usage: python zlp_native.py BURSTS_DIR OUT.npz RECEIVER LIST      LIST e.g. "9,12,13"
Per burst (complete frames, master imaging rows 32..511, receiver columns 0..767):
  baseline b = per-pixel median over the frames; x = frame - b; sigma = 1.4826*MAD over frames (per pixel)
  mean_x, std_x                      (480 x 768)
  hits_k[k]                          number of frames with x > k*sigma, k in KS   (480 x 768 uint16)   native rows
  hitsb_k[k]                         the same after binning the rows by 4 in every frame (120 x 768)
  hist                               per column histogram of x (counts) over rows and frames: edges HEDGES (768 x nbins uint32)
  sigma_med, frames
Nothing is written to the burst files.
"""
import json, os, sys, time
import h5py, numpy as np

root, out, rx, spec = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
bursts = [int(s) for s in spec.split(",")]
KS = np.array([3, 4, 5, 6, 8, 10], float)
HEDGES = np.arange(-600, 4001, 25, dtype=np.float64)
R0, R1, C1 = 32, 512, 768
res = {}
for k in bursts:
    path = f"{root}/stem_burst_rx{rx}_{k}_raw.h5"
    if not os.path.exists(path):
        print(f"burst {k}: MISSING {path}", flush=True); continue
    t0 = time.time()
    with h5py.File(path, "r") as f:
        ds = f["/frames"]; n = ds.shape[0]
        cov = np.array([(ds[i, :512, :] != 0).mean() for i in range(n)])
        keep = np.flatnonzero(cov >= cov.max() - 0.002)
        A = np.stack([ds[int(i), R0:R1, 0:C1] for i in keep]).astype(np.float32)      # (F,480,768)
    F = A.shape[0]
    base = np.median(A, axis=0)
    X = A - base
    sig = 1.4826 * np.median(np.abs(X), axis=0) + 1e-3
    mean_x = X.mean(axis=0); std_x = X.std(axis=0)
    hits = np.stack([(X > kk * sig).sum(axis=0).astype(np.uint16) for kk in KS])          # (K,480,768)
    Xb = X.reshape(F, 120, 4, C1).mean(axis=2)                                            # binned in every frame
    sigb = 1.4826 * np.median(np.abs(Xb), axis=0) + 1e-3
    hitsb = np.stack([(Xb > kk * sigb).sum(axis=0).astype(np.uint16) for kk in KS])       # (K,120,768)
    hist = np.stack([np.histogram(X[:, :, c].ravel(), bins=HEDGES)[0] for c in range(C1)]).astype(np.uint32)
    res[k] = dict(mean_x=mean_x.astype(np.float32), std_x=std_x.astype(np.float32), sigma=sig.astype(np.float32), hits=hits, hitsb=hitsb, hist=hist, frames=F,
                  sigma_med=float(np.median(sig)), sigmab_med=float(np.median(sigb)))
    print(f"burst {k}: {F} frames, median per-pixel sigma {np.median(sig):.1f} counts (binned {np.median(sigb):.1f}), "
          f"mean x at max column {mean_x.mean(axis=0).max():.1f}, {time.time() - t0:.1f} s", flush=True)
flat = {"KS": KS, "HEDGES": HEDGES, "bursts": np.array(list(res))}
for k, r in res.items():
    for key, v in r.items(): flat[f"b{k}_{key}"] = np.asarray(v)
np.savez(out, **flat)
print(f"wrote {out}: bursts {list(res)}")
