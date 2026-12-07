"""READ-ONLY: per-ROW means (over frames) of the reference rows 0-31 and 992-1023, full 3840 columns, of selected bursts and the dark.
Layout v2 (receiver frame): top half: row 0 pattern, row 1 meta, rows 2-31 BLR; bottom half: row 1023 pattern, 1022 meta, 992-1021 BLR.
Purpose: see which reference rows are non-zero after the dark subtraction and what the BLR baseline would be with the right 30 rows."""
import os, sys, glob, numpy as np, h5py
bdir, outp = sys.argv[1], sys.argv[2]
SEL = [("dark_subtracted", 43, 0), ("dark_subtracted", 48, 0), ("dark_subtracted", 48, 1), ("dark_blr", 45, 0),
       ("raw_filtered", 41, 0), ("raw_filtered", 41, 1), ("raw", 40, 0), ("raw", 40, 1)]
save = {}
for stage, n, rx in SEL:
    p = os.path.join(bdir, f"stem_burst_rx{rx}_{n}_{stage}.h5")
    if not os.path.exists(p):
        print("MISSING", p); continue
    with h5py.File(p, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        top = np.zeros((32, 3840)); bot = np.zeros((32, 3840)); nf = ds.shape[0]
        for i in range(0, nf, 16):
            x = ds[i:i + 16].astype(np.float32)
            top += x[:, 0:32, :].sum(axis=0); bot += x[:, 992:1024, :].sum(axis=0)
    save[f"{stage}|{n}|rx{rx}|top"] = (top / nf).astype(np.float32); save[f"{stage}|{n}|rx{rx}|bot"] = (bot / nf).astype(np.float32)
    print(f"{stage} {n} rx{rx}: rows 0-31 row means", np.round(top.mean(axis=1) / nf, 1).tolist(), flush=True)
for d in ("dark_20261111_212748", "dark_20261111_211546"):
    with h5py.File(os.path.join(bdir, "darks", d + ".h5"), "r") as f:
        a = np.asarray(f["processed"] if "processed" in f else f[next(iter(f.keys()))]).astype(np.float64)
    if a.ndim == 3: a = a.mean(axis=0)
    save[f"dark|{d}|top"] = a[0:32].astype(np.float32); save[f"dark|{d}|bot"] = a[992:1024].astype(np.float32)
    print("dark", d, "row means rows 0-31", np.round(a[0:32].mean(axis=1), 1).tolist())
np.savez_compressed(outp, **save); print("saved", outp, os.path.getsize(outp))
