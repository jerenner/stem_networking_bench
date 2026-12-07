"""READ-ONLY (runs on igx-daq2): reduce the ZLP-sweep bursts to small arrays for the map analysis.

usage: python zlp_extract.py BURSTS_DIR OUT.npz [RECEIVER=0] [FIRST=0] [LAST=19]
Per burst file stem_burst_rx<RECEIVER>_<k>_raw.h5 (k = FIRST..LAST): mean of the complete frames of the master half
(top half of the receiver frame; the slave half is empty), imaging rows 32..511 only, binned 4 rows -> 120 rows x 3840
columns. Nothing is subtracted here (raw counts). Also the mean column profile over the 480 imaging rows.
"""
import json
import sys
import time

import h5py
import numpy as np

root, out = sys.argv[1], sys.argv[2]
rx = int(sys.argv[3]) if len(sys.argv) > 3 else 0
first = int(sys.argv[4]) if len(sys.argv) > 4 else 0
last = int(sys.argv[5]) if len(sys.argv) > 5 else 19
ROWS = slice(32, 512)
BIN = 4

means, colsum, used, info, halfdiffs = [], [], [], [], []
for k in range(first, last + 1):
    path = f"{root}/stem_burst_rx{rx}_{k}_raw.h5"
    t0 = time.time()
    with h5py.File(path, "r") as f:
        ds = f["/frames"]
        n = ds.shape[0]
        # complete master-half frames: fraction of non-zero samples in the top half (rows 0..511)
        cov = np.array([(ds[i, :512, :] != 0).mean() for i in range(n)])
        keep = np.flatnonzero(cov >= cov.max() - 0.002)
        acc = np.zeros((ROWS.stop - ROWS.start, ds.shape[2]), np.float64)
        acc2 = np.zeros_like(acc)  # second half of the kept frames (time order) -> within-burst change
        half = len(keep) // 2
        for n_i, i in enumerate(keep):
            frame = ds[int(i), ROWS, :]
            acc += frame
            if n_i >= half:
                acc2 += frame
        acc2 /= max(1, len(keep) - half)
        acc1 = (acc - acc2 * (len(keep) - half)) / max(1, half)
        halfdiff = (acc2 - acc1)  # mean of the last frames minus mean of the first frames
        acc /= len(keep)
        attrs = {key: (int(v) if np.issubdtype(type(v), np.integer) else str(v))
                 for key, v in ds.attrs.items() if key in ("first_frame", "last_frame_exclusive", "capture_index", "receiver_id")}
    binned = acc.reshape(-1, BIN, acc.shape[1]).mean(axis=1).astype(np.float32)
    means.append(binned)
    halfdiffs.append(halfdiff.reshape(-1, 16, halfdiff.shape[1]).mean(axis=1).astype(np.float32))  # 30 row bins of 16
    colsum.append(acc.mean(axis=0))
    used.append(len(keep))
    info.append({"burst": k, "file": path.split("/")[-1], "frames_used": int(len(keep)), "frames": int(n),
                 "coverage_max": round(float(cov.max()), 4), **attrs})
    print(f"burst {k:2d}: {len(keep)}/{n} complete frames, top-half coverage {cov.max():.3f}, {time.time() - t0:.1f} s", flush=True)

means = np.stack(means)
colsum = np.stack(colsum)
np.savez(out, means=means, halfdiff=np.stack(halfdiffs), colsum=colsum, frames_used=np.array(used), info=json.dumps(info), rows="32..511 binned 4",
         receiver=rx)
print(f"wrote {out}: means {means.shape} {means.nbytes / 1e6:.1f} MB")

# quick text summary: columns standing out against the median over the sweep bursts (line moves, so the median is background)
bg = np.median(colsum[: min(len(colsum), 19)], axis=0)
for k in range(len(colsum)):
    d = colsum[k] - bg
    top = np.argsort(d)[::-1][:6]
    print(f"burst {first + k:2d}: max excess {d.max():7.1f} counts; top columns " + " ".join(f"{c}({d[c]:.0f})" for c in sorted(top)))
