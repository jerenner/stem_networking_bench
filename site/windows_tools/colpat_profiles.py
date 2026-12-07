"""READ-ONLY: column profiles of burst files per stage (fixed-column-pattern investigation, 2026-11-11 data).
For every burst file (rx0 and rx1) and for the dark files: mean over frames and rows of
  top half imaging rows 32-511, bottom half imaging rows 512-991, reference rows 0-31, reference rows 992-1023
(per column, 3840 values) plus the same for the first and the second half of the frames (stability inside a burst).
Output: colpat_data_results.txt (an .npz) + a text summary. Frames are processed in chunks (floats need ~2 GB per file).
usage: python colpat_profiles.py BURSTDIR OUT.npz   (stage:numbers list inside SPEC)"""
import os, sys, glob, time
import numpy as np
import h5py

H, W = 1024, 3840
SPEC = {   # stage -> burst numbers (2026-11-11 evening, 21:15-21:55 PST)
    "raw": [35, 39, 40], "raw_filtered": [41],
    "dark_subtracted": [43, 48], "dark_blr": [44, 45], "corrected": [46, 49], "thresholded": [47, 50],
}
DARKS = ["dark_20261111_212748", "dark_20261111_211546"]   # newest = the one handed to the receiver (check), the one before
BLOCKS = {"top": (32, 512), "bot": (512, 992), "reftop": (0, 32), "refbot": (992, 1024)}


def profiles_of_frames(arr):          # arr [F,H,W] float32 -> dict block -> [W] mean over F and rows
    return {b: arr[:, r0:r1, :].astype(np.float64).mean(axis=(0, 1)) for b, (r0, r1) in BLOCKS.items()}


def burst_profiles(path, chunk=16):
    with h5py.File(path, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        nf = ds.shape[0]
        out = {"first": {b: np.zeros(W) for b in BLOCKS}, "second": {b: np.zeros(W) for b in BLOCKS}}
        cnt = {"first": 0, "second": 0}
        for i in range(0, nf, chunk):
            x = ds[i:i + chunk].astype(np.float32)
            half = "first" if i < nf // 2 else "second"
            p = profiles_of_frames(x)
            for b in BLOCKS:
                out[half][b] += p[b] * x.shape[0]
            cnt[half] += x.shape[0]
        for half in out:
            for b in BLOCKS:
                out[half][b] /= max(cnt[half], 1)
        st = ds.attrs.get("processing_stage"); st = st.decode() if isinstance(st, bytes) else st
        return out, nf, st, str(ds.dtype)


def main():
    bdir, outp = sys.argv[1], sys.argv[2]
    save = {}
    t0 = time.time()
    for stage, nums in SPEC.items():
        for n in nums:
            for rx in (0, 1):
                hits = glob.glob(os.path.join(bdir, f"stem_burst_rx{rx}_{n}_{stage}.h5"))
                if not hits:
                    print(f"MISSING {stage} {n} rx{rx}"); continue
                prof, nf, st, dt = burst_profiles(hits[0])
                for half in prof:
                    for b in BLOCKS:
                        save[f"{stage}|{n}|rx{rx}|{half}|{b}"] = prof[half][b].astype(np.float32)
                tot = (prof["first"]["top"] + prof["second"]["top"]) / 2
                print(f"{stage:16s} {n:3d} rx{rx} frames {nf} {dt} stage-attr {st}: top-half profile mean {tot.mean():9.3f} std {tot.std():8.3f}  "
                      f"core std {tot[768:].std():8.3f}  ({time.time() - t0:.0f}s)", flush=True)
    for d in DARKS:
        p = os.path.join(bdir, "darks", d + ".h5")
        if not os.path.exists(p):
            print("MISSING dark", d); continue
        with h5py.File(p, "r") as f:
            key = "processed" if "processed" in f else next(iter(f.keys()))
            a = np.asarray(f[key]).astype(np.float64)
            attrs = {k: (v.decode() if isinstance(v, bytes) else str(v))[:200] for k, v in f[key].attrs.items()}
        if a.ndim == 3:
            a = a.mean(axis=0)
        for b, (r0, r1) in BLOCKS.items():
            save[f"dark|{d}|{b}"] = a[r0:r1].mean(axis=0).astype(np.float32)
        print(f"dark {d}: shape {a.shape}, top-half mean {a[32:512].mean():.2f}, attrs {attrs}")
    np.savez_compressed(outp, **save)
    print("saved", outp, os.path.getsize(outp), "bytes;", len(save), "arrays;", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
