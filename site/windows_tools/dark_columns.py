"""READ-ONLY (runs ON igx-daq2): per-column noise of a DARK (beam off) from the dark file's /dark_stddev, for comparison with the burst noise.

The dark builder stores the per-pixel temporal standard deviation of the 128 raw frames of the dark in /dark_stddev (same pixel order as the
dark, /processed). With the beam off this is the pure read noise per column. Output (npz): sig_col [3840] = median over the present imaging
rows of dark_stddev; mean_col [3840] = mean of the dark (/processed) over those rows; pres_col; plus the file's dark_meta_json text.
usage: python dark_columns.py DARK.h5 OUT.npz
"""
import sys

import h5py
import numpy as np

H, W = 1024, 3840
IMAGING = np.r_[32:512, 512:992]
path, out = sys.argv[1], sys.argv[2]
with h5py.File(path, "r") as f:
    std = f["/dark_stddev"][...].reshape(H, W).astype(np.float64)
    dark = f["/processed"][...].reshape(H, W).astype(np.float64)
    meta = f["/processed"].attrs.get("dark_meta_json")
    meta = (meta.decode() if isinstance(meta, bytes) else str(meta)) if meta is not None else ""
present = np.zeros((H, W), dtype=bool)
present[IMAGING] = (dark[IMAGING] != 0) & (std[IMAGING] > 0)
sig = np.full(W, np.nan)
mean = np.full(W, np.nan)
pres = present.sum(axis=0)
for c in range(W):
    if pres[c] >= 20:
        sig[c] = np.median(std[present[:, c], c])
        mean[c] = dark[present[:, c], c].mean()
np.savez_compressed(out, sig_col=sig, mean_col=mean, pres_col=pres, meta=np.array(meta))
print("dark file:", path)
print("dark_meta_json:", meta if meta else "none (built before it was recorded)")
zlp = sig[:768]
print(f"present columns: {int(np.isfinite(sig).sum())} of {W}; median noise over the ZLP block {np.nanmedian(zlp):.2f}, over the core {np.nanmedian(sig[768:]):.2f}")
print("wrote", out)
