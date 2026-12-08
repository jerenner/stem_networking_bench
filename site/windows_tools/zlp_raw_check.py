"""READ-ONLY: are the ZLP pixels in a RAW burst all zero, saturated, or normal? (user 2026-12-08: in the GUI the ZLP looks all zero)

Frame [F,1024,3840] int16 (12-bit two's complement, -2048..2047). Columns 0..767 = ZLP (4 read passes of 192 columns, the block stays
in place under every sensor remap), 768..3839 = CORE. Master-only: half of the tiles are missing (zero-filled).
For each file and region (ZLP pass 0-3, CORE) x (top rows 0-511 / bottom 512-1023) this prints:
  share of samples exactly 0, at -2048 / 2047 (12-bit rails), at the region's most common value; 32x32 blocks that are 0 in ALL frames
  (missing tiles OR a dead region); mean, percentiles, spatial std of the per-pixel mean, mean temporal std (noise) of non-zero pixels.
Then per 32-column group of the ZLP: mean / noise / zero / rail shares. And the same region means for the newest dark file.
Usage: python zlp_raw_check.py [--frames 32] [--dark DARK.h5] burst.h5 [...]"""
import argparse
import json
import sys

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("h5py is not importable with this python")

ZLP_COLS, PASS = 768, 192
REGIONS = [("ZLP pass%d" % p, p * PASS, (p + 1) * PASS) for p in range(4)] + [("CORE", ZLP_COLS, 3840)]
HALVES = [("top", 0, 512), ("bottom", 512, 1024)]


def text(value):
    return value.decode() if isinstance(value, bytes) else value


def attrs_line(ds, f):
    out = []
    for key in ("receiver_id", "processing_stage", "first_frame", "sensor_remap", "processing_state"):
        for holder in (ds.attrs, f.attrs):
            if key in holder:
                v = text(holder[key])
                if key == "sensor_remap":
                    try:
                        v = json.loads(v).get("name")
                    except Exception:
                        pass
                out.append("%s=%s" % (key, str(v)[:60]))
                break
    return " ".join(out)


def region_stats(x, name):
    """x: [F, rows, cols] int16 of one region."""
    f, h, w = x.shape
    n = x.size
    zero = np.count_nonzero(x == 0) / n
    lo = np.count_nonzero(x == -2048) / n
    hi = np.count_nonzero(x == 2047) / n
    vals, counts = np.unique(x[:, ::4, ::4], return_counts=True)
    mode, mode_share = int(vals[counts.argmax()]), counts.max() / counts.sum()
    hb, wb = h // 32, w // 32
    blocks = x[:, :hb * 32, :wb * 32].reshape(f, hb, 32, wb, 32)
    dead_blocks = int(np.count_nonzero(~blocks.any(axis=(0, 2, 4))))
    pix_nonzero = x.any(axis=0)
    line = "  %-10s %-6s zero %6.2f%%  -2048 %5.2f%%  2047 %5.2f%%  mode %5d (%5.1f%%)  all-zero 32x32 blocks %3d/%-3d" % (
        name[0], name[1], 100 * zero, 100 * lo, 100 * hi, mode, 100 * mode_share, dead_blocks, hb * wb)
    if pix_nonzero.any():
        live = x[:, pix_nonzero].astype(np.float32)
        mean_pix = live.mean(axis=0)
        p1, p50, p99 = np.percentile(live[:, ::7], [1, 50, 99])
        line += "\n  %17s live pixels %d/%d: mean %8.1f  p1/p50/p99 %6.0f/%6.0f/%6.0f  spatial std %6.1f  noise (temporal std) %5.2f" % (
            "", pix_nonzero.sum(), pix_nonzero.size, live.mean(), p1, p50, p99, mean_pix.std(), live.std(axis=0).mean())
    else:
        line += "\n  %17s NO live pixel (every sample 0 in every frame)" % ""
    return line


def zlp_groups(x):
    print("  ZLP per 32-column group (cols): mean of live pixels / noise / zero% / rail% ; '-' = all zero")
    for hname, r0, r1 in HALVES:
        parts = []
        for c0 in range(0, ZLP_COLS, 32):
            g = x[:, r0:r1, c0:c0 + 32]
            live = g[:, g.any(axis=0)].astype(np.float32)
            if live.size == 0:
                parts.append("%3d:-" % c0)
                continue
            rail = np.count_nonzero((g == -2048) | (g == 2047)) / g.size
            parts.append("%3d:%.0f/%.1f/%.0f/%.0f" % (c0, live.mean(), live.std(axis=0).mean(), 100 * np.count_nonzero(g == 0) / g.size, 100 * rail))
        print("   %s:" % hname)
        for i in range(0, len(parts), 6):
            print("     " + "  ".join(parts[i:i + 6]))


def check_burst(path, frames):
    print("=" * 110)
    print(path)
    with h5py.File(path, "r") as f:
        ds = f["/frames"] if "/frames" in f else f[list(f.keys())[0]]
        print("  shape %s dtype %s  %s" % (ds.shape, ds.dtype, attrs_line(ds, f)))
        n = min(frames, ds.shape[0])
        start = 8 if ds.shape[0] >= n + 8 else 0  # skip the first frames (old rx0 zero prefix)
        x = np.asarray(ds[start:start + n])
    print("  frames used: %d..%d" % (start, start + n - 1))
    if x.dtype.kind == "f":
        print("  NOTE: float file (not raw): rails/zero shares refer to processed values")
    for rname, c0, c1 in REGIONS:
        for hname, r0, r1 in HALVES:
            print(region_stats(x[:, r0:r1, c0:c1], (rname, hname)))
    zlp_groups(x[:, :, :ZLP_COLS])


def check_dark(path):
    print("=" * 110)
    print("DARK", path)
    with h5py.File(path, "r") as f:
        key = "/processed" if "/processed" in f else None
        if key is None:
            print("  no /processed dataset; keys:", list(f.keys()))
            return
        d = np.asarray(f[key], dtype=np.float32)
        print("  /processed shape %s" % (d.shape,))
        d = d.reshape(-1, d.shape[-2], d.shape[-1])[0] if d.ndim > 2 else d
        meta = f[key].attrs.get("dark_meta_json", f.attrs.get("dark_meta_json"))
    if meta is not None:
        try:
            m = json.loads(text(meta))
            print("  meta: remap %s  gain %s" % ((m.get("sensor_remap") or {}).get("name") if isinstance(m.get("sensor_remap"), dict) else m.get("sensor_remap"),
                                                 ((m.get("context") or {}).get("zlp_gain") or {}).get("label")))
        except Exception:
            pass
    for rname, c0, c1 in REGIONS:
        for hname, r0, r1 in HALVES:
            r = d[r0:r1, c0:c1]
            if r.size == 0:
                print("  %-10s %-6s (outside the dark frame)" % (rname, hname))
                continue
            print("  %-10s %-6s mean %8.1f  min %7.1f  max %7.1f  exactly-0 %6.2f%%" % (rname, hname, r.mean(), r.min(), r.max(), 100 * np.mean(r == 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--dark")
    a = ap.parse_args()
    for p in a.files:
        try:
            check_burst(p, a.frames)
        except Exception as e:
            print("  ERROR reading %s: %s" % (p, e))
    if a.dark:
        try:
            check_dark(a.dark)
        except Exception as e:
            print("  ERROR reading dark: %s" % e)


if __name__ == "__main__":
    main()
