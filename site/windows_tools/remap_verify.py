"""READ-ONLY check of the receiver-side sensor remap (runs ON igx-daq2).

A native-order dark frame (the mean dark file handed to the receiver BEFORE the remap, /processed 1024x3840) is mapped with the
receiver's own tables (the same sensor_remaps.json the receiver loaded) and compared with the mean of a burst taken UNDER the remap
(beam off). If the receiver remaps correctly, the fixed pixel pattern of the dark matches the mapped dark far better than it
matches the unmapped one. Reported: correlation of the two frames' pixel patterns (after removing each frame's per-block mean) for
all imaging pixels and separately for ZLP / core and for columns that are / are not vertically flipped (a wrong row flip shows up
there), for the mapped dark, the unmapped dark, and the dark with the flips left out.
usage: python remap_verify.py TABLES.json MAPNAME NATIVE_DARK.h5 BURST_FILE [BURST_FILE ...]
"""
import json
import sys

import h5py
import numpy as np

H, W = 1024, 3840
TOP, BOT = (32, 512), (512, 992)


def load_tables(path, name):
    maps = json.load(open(path))["maps"]
    col = np.array(maps[name]["col"], dtype=int)
    vflip = np.zeros(W, dtype=bool)
    vflip[maps[name]["vflip"]] = True
    return col, vflip, maps[name].get("hash")


def apply_remap(native, col, vflip, flips=True):
    out = np.empty_like(native)
    out[:, col] = native
    if flips:
        idx = np.flatnonzero(vflip)
        out[:, idx] = out[::-1, idx]
    return out


def burst_mean(path, frames=32):
    with h5py.File(path, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        info = {k: (ds.attrs[k].decode() if isinstance(ds.attrs[k], bytes) else ds.attrs[k])
                for k in ("processing_stage", "sensor_remap", "receiver_id") if k in ds.attrs}
        n = min(frames, ds.shape[0])
        # Each receiver only fills the tiles it receives (master-only: about half the frame), so "complete" = the burst's normal fill
        # level: keep the frames whose non-zero pixel count is within 2% of the best frame (drops frames with lost packets).
        data = [ds[i] for i in range(n)]
        counts = np.array([np.count_nonzero(x) for x in data])
        keep = counts >= 0.98 * counts.max() if counts.size and counts.max() > 0 else np.zeros(n, dtype=bool)
        info["nonzero_fraction"] = round(float(counts.max()) / (H * W), 3) if counts.size else 0.0
        acc = np.zeros((H, W))
        good = 0
        for frame, ok in zip(data, keep):
            if ok:
                acc += frame.astype(np.float64)
                good += 1
    return (acc / good if good else None), good, info


def corr(a, b, mask):
    """Pearson correlation of the pixel patterns on `mask` after subtracting each block's median (removes the offset only)."""
    x, y = a[mask], b[mask]
    x = x - np.median(x)
    y = y - np.median(y)
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else float("nan")


def main():
    tables, name, dark_path = sys.argv[1], sys.argv[2], sys.argv[3]
    col, vflip, table_hash = load_tables(tables, name)
    with h5py.File(dark_path, "r") as f:
        dark = f["/processed"][...].astype(np.float64).reshape(H, W)   # stored as (1, H, W) or (H, W)
        meta = f["/processed"].attrs.get("dark_meta_json")
    print(f"tables {tables}: map {name}, hash {table_hash}, {int(vflip.sum())} flipped columns")
    print(f"native dark {dark_path}: shape {dark.shape}, dark_meta_json: {meta if meta else 'none (taken before it was recorded)'}")
    candidates = {"mapped dark (receiver tables)": apply_remap(dark, col, vflip),
                  "mapped dark WITHOUT the vertical flips": apply_remap(dark, col, vflip, flips=False),
                  "UNMAPPED dark (native order)": dark}
    rows = np.zeros((H, W), dtype=bool)
    rows[TOP[0]:TOP[1], :] = True
    rows[BOT[0]:BOT[1], :] = True
    regions = {"all imaging pixels": np.ones(W, dtype=bool), "ZLP (cols 0-767)": np.arange(W) < 768,
               "core (cols 768-3839)": np.arange(W) >= 768, "flipped columns": vflip, "non-flipped columns": ~vflip}
    for path in sys.argv[4:]:
        mean, used, info = burst_mean(path)
        print(f"\nburst {path}\n  attrs {info}; frames used {used}")
        if mean is None:
            print("  no complete frame in this burst")
            continue
        for label, cand in candidates.items():
            valid = rows & (mean != 0) & (cand != 0)
            print(f"  vs {label}:")
            for rname, rmask in regions.items():
                m = valid & rmask[None, :]
                print(f"      {rname:24s} corr {corr(mean, cand, m):+.3f}   ({int(m.sum()):,} px)")


if __name__ == "__main__":
    main()
