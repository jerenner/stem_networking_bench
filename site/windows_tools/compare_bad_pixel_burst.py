"""READ-ONLY (runs on igx-daq2 host python with numpy+h5py): compare the receiver's bad-pixel-filtered burst with the CPU reference.
usage: python3 compare_bad_pixel_burst.py input.h5 mask.h5 out_raw_filtered.h5 [out_raw.h5]
  * ref = bad_pixel_filter_ref.filter_frames(input, mask)  must equal the receiver's raw_filtered burst bit for bit
  * the receiver's unfiltered raw burst (if given) must equal the input bit for bit"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bad_pixel_filter_ref as ref  # noqa: E402
import h5py  # noqa: E402


def load(path):
    with h5py.File(path, "r") as f:
        key = "frames" if "frames" in f else next(iter(f.keys()))
        ds = f[key]
        attrs = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in ds.attrs.items()}
        return ds[...], attrs


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    x, _ = load(sys.argv[1])
    with h5py.File(sys.argv[2], "r") as f:
        mask = f["bad_pixel_candidates"][...]
    out, attrs = load(sys.argv[3])
    print(f"input {x.shape} {x.dtype}; mask candidates {int(mask.sum())}; receiver output {out.shape} {out.dtype}")
    print("receiver output attrs: processing_stage =", attrs.get("processing_stage"), "| bad_pixel_filter =", attrs.get("bad_pixel_filter"))
    ok = True
    if out.shape != x.shape or out.dtype != x.dtype:
        print("FAIL: shape/dtype differs from the input")
        sys.exit(1)
    changed = int((out != x).sum())
    print(f"pixels changed by the receiver filter: {changed} ({changed / x.shape[0]:.1f} per frame)")
    print("computing the CPU reference (about a minute) ...", flush=True)
    y, n = ref.filter_frames(x, mask, 64, 2, 32)
    mism = int((out != y).sum())
    print(f"CPU reference replaced {n} pixels; receiver output differs from the reference in {mism} pixels")
    if mism:
        ok = False
        idx = np.argwhere(out != y)[:8]
        for f, r, c in idx:
            print(f"  frame {f} row {r} col {c}: input {x[f, r, c]} receiver {out[f, r, c]} reference {y[f, r, c]}")
    if changed != n:
        ok = False
        print(f"FAIL: changed pixel count {changed} != reference replaced {n}")
    if len(sys.argv) > 4:
        raw, rattrs = load(sys.argv[4])
        same = bool((raw == x).all())
        print(f"unfiltered raw burst equals the input: {same} (processing_stage = {rattrs.get('processing_stage')})")
        ok = ok and same
    # sanity: what was replaced looks like dots (pattern words) and stays inside the candidate channels
    diff = out != x
    if diff.any():
        f, r, c = np.nonzero(diff)
        vals = x[f, r, c].astype(np.int32)
        print(f"replaced input words that match the 0x7C pattern: {100 * float(((vals & 127) == 124).mean()):.1f}%; "
              f"inside the candidate mask: {100 * float((mask[r, c] != 0).mean()):.1f}%")
    print("RESULT:", "PASS (bit-exact with the CPU reference)" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
