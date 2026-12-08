"""READ-ONLY (runs on igx-daq2): reduce a list of ZLP-scan bursts to small arrays.

usage: python zlp_extract2.py BURSTS_DIR OUT.npz RECEIVER LIST      LIST e.g. "2-59,91-102"
Per file stem_burst_rx<RECEIVER>_<k>_raw.h5: mean of the complete frames of the master half, imaging rows 32..511, binned 4 rows
-> 120 x 3840 (raw counts, nothing subtracted). Missing files are skipped and reported. Also stores file times and frame numbers.
"""
import json, os, sys, time
import h5py, numpy as np

root, out, rx, spec = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
idx = []
for part in spec.split(","):
    a, _, b = part.partition("-"); idx += list(range(int(a), int(b or a) + 1))
ROWS = slice(32, 512); BIN = 4
means, used, ks, mt, ff, info = [], [], [], [], [], []
for k in idx:
    path = f"{root}/stem_burst_rx{rx}_{k}_raw.h5"
    if not os.path.exists(path):
        print(f"burst {k}: MISSING {path}", flush=True); continue
    t0 = time.time()
    with h5py.File(path, "r") as f:
        ds = f["/frames"]; n = ds.shape[0]
        cov = np.array([(ds[i, :512, :] != 0).mean() for i in range(n)])
        keep = np.flatnonzero(cov >= cov.max() - 0.002)
        acc = np.zeros((ROWS.stop - ROWS.start, ds.shape[2]), np.float64)
        for i in keep: acc += ds[int(i), ROWS, :]
        acc /= len(keep)
        first = int(ds.attrs.get("first_frame", -1)); stage = str(ds.attrs.get("processing_stage", "?")); dt = str(ds.dtype)
    means.append(acc.reshape(-1, BIN, acc.shape[1]).mean(axis=1).astype(np.float32))
    used.append(len(keep)); ks.append(k); mt.append(os.stat(path).st_mtime); ff.append(first)
    info.append({"burst": k, "frames_used": int(len(keep)), "coverage_max": round(float(cov.max()), 4), "first_frame": first, "stage": stage, "dtype": dt})
    print(f"burst {k:3d}: {len(keep)}/{n} frames, coverage {cov.max():.3f}, first_frame {first}, stage {stage} {dt}, {time.time() - t0:.1f} s", flush=True)
np.savez(out, means=np.stack(means), indices=np.array(ks), frames_used=np.array(used), mtime=np.array(mt), first_frame=np.array(ff),
         info=json.dumps(info), rows="32..511 binned 4", receiver=rx)
print(f"wrote {out}: {len(ks)} bursts, means {np.stack(means).shape}")
