"""READ-ONLY (runs ON igx-daq2): per-column statistics of the ZLP block for every processing layer of a burst set.

Question: is the column structure seen in the accumulated counted (thresholded) frames already present in raw, raw_filtered, dark_subtracted,
dark_blr, corrected? Is noise or signal gain a function of the sensor column? For every burst (stage N, receiver rx) and the 768 native ZLP columns
(4 read passes x 192) it reduces the frames to:
  mu_col   mean over the present imaging rows of the temporal mean of each pixel
  sig_col  median over the present imaging rows of the temporal standard deviation of each pixel
  nz_col   mean over the present imaging rows of the fraction of frames in which the pixel is non-zero (counting rate of thresholded data)
  pres_col number of present imaging pixels in the column
  bin_mu / bin_var / bin_n  [768, NB] photon-transfer data: pixels of the column sorted into NB bins of their temporal mean; mean of mean, mean of variance, count
  row_mu   [1024] mean over the ZLP columns of the temporal mean, per row (beam profile along the rows)
Pixels that no frame of the RAW burst of the same receiver fills (missing tiles, master-only half) are ignored in all layers.
usage: python zlp_layers.py BURSTDIR OUT.npz [--list] [--spec 131:raw,132:raw_filtered,133:dark_subtracted,...]
"""
import argparse
import glob
import os
import sys
import time

import h5py
import numpy as np

H, ZLP = 1024, 768
NB = 12
IMAGING = np.r_[32:512, 512:992]
DEFAULT_SPEC = "131:raw,132:raw_filtered,133:dark_subtracted,134:dark_subtracted,135:dark_blr,136:corrected,137:thresholded"


def find_file(burstdir, number, rx):
    hits = sorted(glob.glob(os.path.join(burstdir, f"stem_burst_rx{rx}_{number}_*.h5")))
    return hits[0] if hits else None


def load_zlp(path, frames_max=128, integer_stage=True):
    """-> Z [F, H, 768] float32 of the complete frames, stage attr, coverage."""
    with h5py.File(path, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        stage = ds.attrs.get("processing_stage")
        stage = stage.decode() if isinstance(stage, bytes) else stage
        zs, cov = [], []
        for i in range(min(ds.shape[0], frames_max)):
            fr = ds[i]
            cov.append(float((fr != 0).mean()))
            zs.append(np.ascontiguousarray(fr[:, :ZLP]).astype(np.float32))
    cov = np.array(cov)
    # Complete frames by the non-zero fraction: valid only for the integer raw stages. Float stages hold legitimate zeros (thresholded:
    # most pixels, zero-flagged pixels, ...), so all frames are used there (receiver 1 then includes its few frames with lost tiles: prefer rx0).
    if integer_stage and cov.max() > 0:
        keep = np.flatnonzero(cov >= cov.max() - 0.002)
    else:
        keep = np.arange(len(zs))
    return np.stack([zs[i] for i in keep]), stage, float(cov.max())


def reduce_burst(Z, present):
    """Per-column statistics of one burst; present [H, 768] bool pixel mask."""
    mu = Z.mean(axis=0, dtype=np.float64)
    var = Z.var(axis=0, ddof=1, dtype=np.float64) if Z.shape[0] > 1 else np.zeros_like(mu)
    nz = (Z != 0).mean(axis=0)
    out = {k: np.full(ZLP, np.nan) for k in ("mu_col", "sig_col", "nz_col")}
    out["pres_col"] = np.zeros(ZLP, dtype=np.int32)
    out["bin_mu"] = np.full((ZLP, NB), np.nan)
    out["bin_var"] = np.full((ZLP, NB), np.nan)
    out["bin_n"] = np.zeros((ZLP, NB), dtype=np.int32)
    imaging = np.zeros(H, dtype=bool)
    imaging[IMAGING] = True
    for c in range(ZLP):
        sel = present[:, c] & imaging
        n = int(sel.sum())
        out["pres_col"][c] = n
        if n < 2 * NB:
            continue
        m, v, z = mu[sel, c], var[sel, c], nz[sel, c]
        out["mu_col"][c] = m.mean()
        out["sig_col"][c] = np.median(np.sqrt(v))
        out["nz_col"][c] = z.mean()
        order = np.argsort(m)
        for b, idx in enumerate(np.array_split(order, NB)):
            out["bin_mu"][c, b] = m[idx].mean()
            out["bin_var"][c, b] = v[idx].mean()
            out["bin_n"][c, b] = len(idx)
    rows = np.where(present.any(axis=1), (mu * present).sum(axis=1) / np.maximum(present.sum(axis=1), 1), np.nan)
    out["row_mu"] = rows
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("burstdir")
    ap.add_argument("out")
    ap.add_argument("--spec", default=DEFAULT_SPEC)
    ap.add_argument("--list", action="store_true", help="only check that the files exist and print their stage attribute")
    o = ap.parse_args()
    spec = [(int(a), b) for a, b in (x.split(":") for x in o.spec.split(","))]
    missing = False          # receiver 0 files missing = fatal; receiver 1 is optional (only receivers with ALL files are analysed)
    absent = {0: False, 1: False}
    print("burst files:")
    for number, stage in spec:
        for rx in (0, 1):
            path = find_file(o.burstdir, number, rx)
            if path is None:
                print(f"  {number} rx{rx} ({stage}): MISSING")
                absent[rx] = True
                missing = missing or rx == 0
                continue
            with h5py.File(path, "r") as f:
                ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
                attr = ds.attrs.get("processing_stage")
                attr = attr.decode() if isinstance(attr, bytes) else attr
                print(f"  {number} rx{rx} ({stage}): {os.path.basename(path)}  {os.path.getsize(path) / 1e9:.2f} GB  shape {ds.shape} {ds.dtype}  "
                      f"stage attr {attr}{'' if attr == stage else '   <-- DIFFERS from the expected stage'}")
    rxs = [rx for rx in (0, 1) if not absent[rx]]
    print(f"receivers analysed: {rxs}" + ("" if len(rxs) == 2 else "  (receiver 1 files are not all present: skipped)"))
    if o.list or missing:
        sys.exit(1 if missing else 0)
    result = {}
    present = {}
    t0 = time.time()
    for rx in rxs:                                         # raw burst first: it defines which pixels exist
        raw_n = next(n for n, s in spec if s == "raw")
        Z, stage, cov = load_zlp(find_file(o.burstdir, raw_n, rx))
        present[rx] = (Z != 0).any(axis=0)
        print(f"rx{rx}: present ZLP pixels {int(present[rx].sum()):,} of {H * ZLP:,} (raw burst {raw_n}, {Z.shape[0]} complete frames, coverage {cov:.3f})", flush=True)
        del Z
    for number, stage in spec:
        for rx in rxs:
            Z, attr, cov = load_zlp(find_file(o.burstdir, number, rx), integer_stage=stage in ("raw", "raw_filtered"))
            red = reduce_burst(Z, present[rx])
            key = f"{stage}_{number}_rx{rx}"
            for name, arr in red.items():
                result[f"{key}__{name}"] = arr
            result[f"{key}__frames"] = np.array([Z.shape[0], cov])
            sig = np.nanmedian(red["sig_col"])
            print(f"{key}: frames {Z.shape[0]}, coverage {cov:.3f}, median over columns: mean {np.nanmedian(red['mu_col']):9.2f}  "
                  f"sigma {sig:7.2f}  nonzero {np.nanmedian(red['nz_col']):.3f}   [{time.time() - t0:.0f} s]", flush=True)
            del Z
    result["spec"] = np.array([f"{n}:{s}" for n, s in spec])
    np.savez_compressed(o.out, **result)
    print("wrote", o.out, f"{os.path.getsize(o.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
