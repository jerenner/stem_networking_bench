"""READ-ONLY check of the bad-pixel filter v2 on a FLOAT burst (stage dark_subtracted, or corrected/dark_blr/thresholded):
per ADC channel (CORE/ZLP 0..7, from make_bad_pixel_mask.channel_map), imaging rows and reference/BLR rows separately:
  * fraction of samples that are EXACTLY 0.0 (flagged samples are set to 0; ordinary dark-subtracted floats are almost never exactly 0)
  * fraction with |value| > 32 and > 64 (the 'bright band' outliers), and the mean value
Expected with the filter v2 working: channels 3/7 show an exact-zero fraction of ~the replaced rate (about 0.5-1%) and an outlier rate
close to the other channels; with the filter off or zero_flagged off the zero fraction is ~0 and ch3/7 outlier rates are high.
usage: python zero_check.py burst.h5 [more.h5]"""
import os
import sys

import numpy as np
import h5py

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_bad_pixel_mask import channel_map  # noqa: E402

H, W, REF = 1024, 3840, 32


def main():
    chmap = channel_map()
    for path in sys.argv[1:]:
        print("=" * 84)
        print(path)
        with h5py.File(path, "r") as f:
            ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
            st = ds.attrs.get("processing_stage"); st = st.decode() if isinstance(st, bytes) else st
            bp = ds.attrs.get("bad_pixel_filter"); bp = bp.decode() if isinstance(bp, bytes) else bp
            print(f"shape {ds.shape} dtype {ds.dtype} stage={st}\nbad_pixel_filter attr={bp}")
            if ds.dtype.kind != "f":
                print("!! not a float burst; use band_analyze.py for raw / raw_filtered")
                continue
            nf = ds.shape[0]
            acc = np.zeros((2, 16, 5))     # rows(imaging/BLR) x channel(CORE0-7,ZLP0-7) x [n, zero, >32, >64, sum]
            regidx = (np.arange(W) < 768).astype(np.int64)
            for r0 in range(0, H, 64):
                x = ds[:, r0:r0 + 64, :]
                for rr in range(x.shape[1]):
                    row = r0 + rr
                    rg = 0 if REF <= row < H - REF else 1
                    key = regidx * 8 + chmap[row].astype(np.int64)
                    v = x[:, rr, :]
                    kf = np.broadcast_to(key[None], v.shape).ravel()
                    vv = v.ravel().astype(np.float64)
                    a = np.abs(vv)
                    acc[rg, :, 0] += np.bincount(kf, minlength=16)
                    acc[rg, :, 1] += np.bincount(kf, weights=(vv == 0).astype(np.float64), minlength=16)
                    acc[rg, :, 2] += np.bincount(kf, weights=(a > 32).astype(np.float64), minlength=16)
                    acc[rg, :, 3] += np.bincount(kf, weights=(a > 64).astype(np.float64), minlength=16)
                    acc[rg, :, 4] += np.bincount(kf, weights=vv, minlength=16)
                print(f"  rows {r0}-{r0 + 63} done", flush=True)
            for rg, label in ((0, "IMAGING rows 32..991"), (1, "REFERENCE/BLR rows 0..31, 992..1023")):
                print("-" * 84)
                print(f"[{label}]")
                print(f"  {'channel':9s} {'samples':>12s} {'exact 0':>9s} {'|v|>32':>9s} {'|v|>64':>9s} {'mean':>8s}")
                for i in range(16):
                    n = acc[rg, i, 0]
                    if n == 0:
                        continue
                    print(f"  {'CORE' if i < 8 else 'ZLP '} ch{i % 8}  {int(n):12d} {acc[rg, i, 1] / n:9.2e} {acc[rg, i, 2] / n:9.2e} {acc[rg, i, 3] / n:9.2e} {acc[rg, i, 4] / n:8.2f}")


if __name__ == "__main__":
    main()
