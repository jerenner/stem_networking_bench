"""READ-ONLY analysis of RAW receiver burst files (HDF5, dataset /frames [F,1024,3840], int16/uint16).

A packet/tile that never arrived is zero-filled by the receiver (strict_complete=false). Real ADC noise never gives a
fully-zero 32x32 block (1024 exact zeros), so exact-zero blocks mark missing data. For each file this prints:
  * attributes (receiver, first_frame, stage, ...)
  * which frames (index inside the burst, 0..127) contain missing data and how much (tile-equivalents = zero blocks / 4)
  * where: a coarse map (8 row bands x 30 column groups of 128 px) of how many frames had that region missing
Writes/changes nothing. Usage: python burst_check.py file1.h5 [file2.h5 ...]"""
import sys

import numpy as np

try:
    import h5py
except ImportError:
    print("h5py is not importable with this python")
    sys.exit(1)

BR = BC = 32          # block size (rows, cols)
CHUNK = 8


def ranges(idx):
    out, start, prev = [], None, None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append((start, prev))
            start = prev = i
    if start is not None:
        out.append((start, prev))
    return ", ".join(f"{a}" if a == b else f"{a}-{b}" for a, b in out) or "none"


def analyse(path):
    print("=" * 78)
    print("file:", path)
    with h5py.File(path, "r") as f:
        key = "frames" if "frames" in f else next(iter(f.keys()))
        ds = f[key]
        print("dataset:", key, ds.shape, ds.dtype)
        for k, v in ds.attrs.items():
            print(f"  attr {k} = {v.decode() if isinstance(v, bytes) else v}")
        stage = ds.attrs.get("processing_stage")
        stage = stage.decode() if isinstance(stage, bytes) else stage
        if stage not in (None, "raw") or ds.dtype.kind == "f":
            print(f"!! stage={stage} dtype={ds.dtype}: zero-fill detection only valid for RAW integer bursts; skipping")
            return
        nf, h, w = ds.shape
        if h % BR or w % BC:
            print("unexpected frame size", h, w)
            return
        nbr, nbc = h // BR, w // BC
        zero_blocks = np.zeros((nf, nbr, nbc), dtype=bool)
        vr = {"min": None, "max": None, "n_out12": 0, "n_neg_wrapped": 0, "n_mid": 0, "n": 0,
              "bad_cols": np.zeros(nbc, dtype=np.int64), "bad_frames": np.zeros(nf, dtype=np.int64),
              "samples": []}
        for s in range(0, nf, CHUNK):
            x = ds[s:s + CHUNK]
            xi = x.view(np.int16) if x.dtype.itemsize == 2 else x.astype(np.int16)
            xu = xi.view(np.uint16)
            mn, mx = int(xi.min()), int(xi.max())
            vr["min"] = mn if vr["min"] is None else min(vr["min"], mn)
            vr["max"] = mx if vr["max"] is None else max(vr["max"], mx)
            out12 = (xi < -2048) | (xi > 2047)          # impossible for a masked 12-bit two's-complement decode
            vr["n_out12"] += int(out12.sum())
            vr["n_neg_wrapped"] += int((xu >= 63488).sum())       # -2048..-1 seen as uint16
            vr["n_mid"] += int(((xu > 2047) & (xu < 63488)).sum())  # neither valid +12bit nor wrapped negative
            vr["n"] += xi.size
            if out12.any():
                vr["bad_cols"] += out12.reshape(x.shape[0], h, nbc, BC).any(axis=(1, 3)).sum(axis=0)
                vr["bad_frames"][s:s + x.shape[0]] = out12.reshape(x.shape[0], -1).sum(axis=1)
                if len(vr["samples"]) < 12:
                    fr, rr, cc = np.nonzero(out12)
                    for j in range(0, len(fr), max(1, len(fr) // 6))[:6]:
                        vr["samples"].append((s + int(fr[j]), int(rr[j]), int(cc[j]), int(xu[fr[j], rr[j], cc[j]]),
                                              int(xi[fr[j], rr[j], cc[j]])))
            z = (x == 0).reshape(x.shape[0], nbr, BR, nbc, BC).sum(axis=(2, 4))
            zero_blocks[s:s + x.shape[0]] = z == BR * BC
    print("-" * 40, "VALUE RANGE (file dtype %s)" % ds.dtype, "-" * 40)
    print(f"min {vr['min']}  max {vr['max']}  (as int16; a masked 12-bit two's-complement decode must stay in -2048..2047)")
    print(f"pixels outside -2048..2047 (as int16): {vr['n_out12']} of {vr['n']} ({100.0 * vr['n_out12'] / vr['n']:.5f}%)")
    print(f"pixels >= 63488 as uint16 (= negative -2048..-1 wrapped): {vr['n_neg_wrapped']} ({100.0 * vr['n_neg_wrapped'] / vr['n']:.5f}%)")
    print(f"pixels 2048..63487 as uint16 (not a valid +12bit value, not a wrapped negative): {vr['n_mid']}")
    if vr["n_out12"]:
        print("=> bits above bit 11 are NOT clean in this file (check wire_sample_encoding attr / receiver build).")
        print("   frames with such pixels:", ranges(np.flatnonzero(vr["bad_frames"]).tolist()))
        print("   128-col groups hit (count of 32-col blocks per frame-set):",
              {int(i) * BC: int(v) for i, v in enumerate(vr["bad_cols"]) if v})
        print("   samples (frame,row,col, uint16, int16):", vr["samples"])
    elif vr["n_neg_wrapped"]:
        print("=> all large uint16 values are just negative 12-bit samples; file is clean. Viewing them as uint16 makes 65000+.")
    per_frame = zero_blocks.reshape(nf, -1).sum(axis=1)
    bad = np.flatnonzero(per_frame)
    full_empty = np.flatnonzero(per_frame == nbr * nbc)
    print(f"frames in burst: {nf}; frames with any missing data: {len(bad)}; completely empty frames: {len(full_empty)}")
    print("frame indices with missing data:", ranges(bad.tolist()))
    print("completely empty frames       :", ranges(full_empty.tolist()))
    tiles = per_frame / 4.0
    print("missing tile-equivalents per frame (zero 32x32 blocks / 4):")
    if len(bad):
        vals, counts = np.unique(tiles[bad], return_counts=True)
        for v, c in zip(vals, counts):
            print(f"   {v:8.2f} tiles missing in {c} frame(s)")
    print(f"total missing data = {per_frame.sum() / (nbr * nbc) / nf * 100:.3f}% of all pixels "
          f"(= {per_frame.sum() / (nbr * nbc):.2f} frame-equivalents of {nf})")
    print("per-frame detail (first 40 bad frames: index, zero blocks, tile-eq):")
    for i in bad[:40]:
        print(f"   frame {int(i):4d}: {int(per_frame[i]):5d} blocks = {per_frame[i] / 4:7.1f} tiles")
    if len(bad):
        rb, cg = 128 // BR, 128 // BC
        m = zero_blocks.reshape(nf, nbr // rb, rb, nbc // cg, cg).all(axis=(2, 4))
        print("coarse map: frames (of %d) where the whole 128x128 region was zero; rows = 128-row bands (0=top),"
              " columns = 128-col groups" % nf)
        counts = m.sum(axis=0)
        print("      " + "".join(f"{c:4d}" for c in range(counts.shape[1])))
        for r in range(counts.shape[0]):
            print(f"  r{r}: " + "".join(f"{int(v):4d}" if v else "   ." for v in counts[r]))
        part = zero_blocks.sum(axis=0)
        print("any-zero 32x32 blocks in >=1 frame:", int((part > 0).sum()), "of", nbr * nbc,
              "; in ALL frames:", int((part == nf).sum()))
        print("per-frame missing in the first/last frames of the burst (blocks): first8",
              per_frame[:8].tolist(), "last8", per_frame[-8:].tolist())


for p in sys.argv[1:]:
    try:
        analyse(p)
    except Exception as e:  # noqa: BLE001
        print("ERROR analysing", p, ":", repr(e))
