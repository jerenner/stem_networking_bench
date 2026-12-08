"""READ-ONLY (runs on igx-daq2): per-frame reduction of the ZLP block (receiver columns 0..767 = 4 read passes of 192) for a list of bursts.

usage: python zlp_native2.py BURSTS_DIR OUT.npz RECEIVER LIST      LIST e.g. "0-32"
Per burst (complete frames, master imaging rows 32..511, receiver columns 0..767, native rows):
  mean_raw   mean of the frames (float32, 480x768)         median  per-pixel median over the frames (int16)
  hits4/6    frames with (value - median) > k*sigma, k = 4, 6 (uint16, 480x768);  hitsb4/6 the same after binning 4 rows in every frame (120x768)
  hist       per-column histogram of (value - median) over rows and frames (768 x nbins)
  sigma_med, frames, mtime, first_frame
Nothing is written to the burst files.
"""
import os, sys, time
import h5py, numpy as np

root, out, rx, spec = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
bursts = []
for part in spec.split(","):
    a, _, b = part.partition("-"); bursts += list(range(int(a), int(b or a) + 1))
KS = (4.0, 6.0); HEDGES = np.arange(-600, 4001, 25, dtype=np.float64); R0, R1, C1 = 32, 512, 768
flat = {"KS": np.array(KS), "HEDGES": HEDGES}; done = []
for k in bursts:
    path = f"{root}/stem_burst_rx{rx}_{k}_raw.h5"
    if not os.path.exists(path):
        print(f"burst {k}: MISSING", flush=True); continue
    t0 = time.time()
    with h5py.File(path, "r") as f:
        ds = f["/frames"]; n = ds.shape[0]
        cov = np.array([(ds[i, :512, :] != 0).mean() for i in range(n)])
        keep = np.flatnonzero(cov >= cov.max() - 0.002)
        A = np.stack([ds[int(i), R0:R1, 0:C1] for i in keep]).astype(np.float32)
        first = int(ds.attrs.get("first_frame", -1))
    F = A.shape[0]; med = np.median(A, axis=0); X = A - med
    sig = 1.4826 * np.median(np.abs(X), axis=0) + 1e-3
    Xb = X.reshape(F, 120, 4, C1).mean(axis=2); sigb = 1.4826 * np.median(np.abs(Xb), axis=0) + 1e-3
    p = f"b{k}_"
    flat[p + "mean_raw"] = A.mean(axis=0).astype(np.float32); flat[p + "median"] = med.astype(np.int16)
    for kk in KS:
        flat[p + f"hits{int(kk)}"] = (X > kk * sig).sum(axis=0).astype(np.uint16)
        flat[p + f"hitsb{int(kk)}"] = (Xb > kk * sigb).sum(axis=0).astype(np.uint16)
    flat[p + "hist"] = np.stack([np.histogram(X[:, :, c].ravel(), bins=HEDGES)[0] for c in range(C1)]).astype(np.uint32)
    flat[p + "meta"] = np.array([F, float(np.median(sig)), float(np.median(sigb)), os.stat(path).st_mtime, first])
    done.append(k)
    print(f"burst {k:3d}: {F} frames, first_frame {first}, per-pixel sigma {np.median(sig):.1f} (binned {np.median(sigb):.1f}), mean(raw) {A.mean():.1f}, {time.time() - t0:.1f} s", flush=True)
flat["bursts"] = np.array(done)
np.savez(out, **flat)
print(f"wrote {out}: bursts {done}")
