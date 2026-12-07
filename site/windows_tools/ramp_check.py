#!/usr/bin/env python3
"""READ-ONLY ADC ramp-test analysis of RAW receiver burst files (HDF5, dataset /frames [F,1024,3840], int16).

Use with the ADS52J90 ramp pattern enabled (adc write all all 0x02 0x0380; reg 0x04 left at 0x0000).
Every ADC channel then outputs a known ramp (+STEP per sample, 12-bit wrap), so any deviation is a bit error
somewhere between the ADC and the receiver, with no sensor signal or dark subtraction involved.

How a sample is traced back (see jesd204b_build_tile.vhd, jesd2axis.vhd, README "fpga_tiles" map, stem_frame_rows.h):
  1. The receiver permutes rows after tile placement (layout v2); this script undoes it -> "stream rows".
  2. One packet = one tile = 4096 samples, row-major.  CORE (link>=6): tile = 32 rows x 128 cols at
     row = half*512 + slot*32, col = 768 + (link-6)*128.  ZLP (link<6): tile = 128 rows x 32 cols at
     row = half*512 + vt*128, col = read*192 + link*32 (slot order: read_then_row default).
  3. The packet is 32 FPGA rows of 128 samples.  Each FPGA row holds 16 consecutive samples of each of 8 ADC channels:
       1:16 (CORE):  col = 16*ch + k           1:4 (ZLP):  col = 32*j + 4*ch + m  (k = 4*j + m)
     Channel ch's time order inside the tile is t = 16*row + k  (512 samples).
  4. Expected: v[t] = (anchor + STEP*t) mod 4096.  anchor = most common (v - STEP*t); STEP = most common diff (or --step).

Usage:  python ramp_check.py burst1.h5 [burst2.h5 ...] [--step N] [--csv errors.csv] [--zlp-slot-order read_then_row|row_then_read]
        python ramp_check.py --selftest
Writes nothing except the optional --csv.  Python 3.7+, numpy; h5py only for real files."""
import argparse
import sys

import numpy as np

H, W = 1024, 3840
HALF = 512
REF_ROWS = 32
MASKED_LINKS = {16, 17, 26, 27, 28, 29}    # "masked, not connected" in SENSOR_CHANNEL_MAP_20261030
LOCK_MIN = 0.5


def orient_row(row):
    """Receiver stream row -> stored row (layout version 2, stem_frame_rows.h)."""
    if REF_ROWS <= row < HALF:
        return REF_ROWS + HALF - 1 - row
    if HALF <= row < H:
        if row < HALF + REF_ROWS:
            return H + HALF - 1 - row
        return row - REF_ROWS
    return row


ORIENT = np.array([orient_row(r) for r in range(H)], dtype=np.int64)     # ORIENT[stream_row] = stored_row


def tile_geometry(half, link, slot, zlp_order="read_then_row"):
    """Return (stream_rows[32,128], cols[32,128]) of the packet's [row, col] samples, in packet order."""
    if link >= 6:
        r0 = half * HALF + slot * 32
        c0 = 768 + (link - 6) * 128
        rr, cc = np.meshgrid(np.arange(32), np.arange(128), indexing="ij")
        return r0 + rr, c0 + cc
    if zlp_order == "read_then_row":
        read, vt = slot // 4, slot % 4
    else:
        read, vt = slot % 4, slot // 4
    r0 = half * HALF + vt * 128
    c0 = read * 192 + link * 32
    rr, cc = np.meshgrid(np.arange(128), np.arange(32), indexing="ij")
    rows, cols = (r0 + rr).reshape(32, 128), (c0 + cc).reshape(32, 128)   # tile row-major -> packet order
    return rows, cols


def to_channels(p, link):
    """p[..., 32, 128] packet -> [..., 8 channels, 512 time-ordered samples]."""
    lead = p.shape[:-2]
    if link >= 6:
        q = p.reshape(lead + (32, 8, 16))                       # [R, ch, k]
        q = np.moveaxis(q, -2, -3)                              # [ch, R, k]
    else:
        q = p.reshape(lead + (32, 4, 8, 4))                     # [R, j, ch, m]
        q = np.moveaxis(q, -2, -4)                              # [ch, R, j, m]
    return q.reshape(lead + (8, 512))


def tiles_for(ids):
    for half in (0, 1):
        for link in range(30):
            for slot in range(16):
                yield half, link, slot


def find_step(chunks):
    cnt = np.zeros(4096, dtype=np.int64)
    for v in chunks:
        d = (v[..., 1:] - v[..., :-1]) & 0xFFF
        cnt += np.bincount(d.ravel(), minlength=4096)
    return int(cnt.argmax()), float(cnt.max()) / max(1, cnt.sum())


def analyse_frames(frames, step=None, zlp_order="read_then_row", csv=None, first_index=0):
    """frames: int array [F, 1024, 3840]. Returns a result dict and prints nothing."""
    F = frames.shape[0]
    stream = frames[:, ORIENT, :]                                # [F, stream_row, col]
    t_idx = np.arange(512)
    # pass 1: gather per-tile channel samples
    tiles = {}
    for half, link, slot in tiles_for(None):
        rows, cols = tile_geometry(half, link, slot, zlp_order)
        p = stream[:, rows, cols].astype(np.int64) & 0xFFF        # [F, 32, 128]
        if not p.any():
            continue                                               # tile missing (zero-filled by receiver)
        tiles[(half, link, slot)] = (to_channels(p, link), rows, cols)
    if not tiles:
        return {"empty": True}
    if step is None:
        step, frac = find_step(v for v, _, _ in tiles.values())
    else:
        frac = float("nan")
    res = {"step": step, "step_frac": frac, "frames": F, "tiles": {}, "errors": [], "samples": 0}
    for key, (v, rows, cols) in tiles.items():
        half, link, slot = key
        x = (v - step * t_idx) & 0xFFF                            # [F, 8, 512]
        flat = x.reshape(F * 8, 512)
        counts = np.zeros((F * 8, 4096), dtype=np.int32)
        np.add.at(counts, (np.repeat(np.arange(F * 8), 512), flat.ravel()), 1)
        anchor = counts.argmax(axis=1).reshape(F, 8)
        lock = counts.max(axis=1).reshape(F, 8) / 512.0
        expected = (anchor[..., None] + step * t_idx) & 0xFFF
        bad = v != expected
        res["samples"] += v.size
        res["tiles"][key] = {"bad": int(bad.sum()), "locked": lock >= LOCK_MIN, "lock": lock, "bad_mask": bad}
        if csv is not None or True:
            ch_rows = to_channels(rows[None], link)[0]            # [8,512] stream rows
            ch_cols = to_channels(cols[None], link)[0]
            fi, ci, ti = np.nonzero(bad & (lock >= LOCK_MIN)[..., None])
            for f, c, t in zip(fi, ci, ti):
                res["errors"].append((first_index + int(f), half, link, slot, int(c), int(t),
                                      int(ORIENT[ch_rows[c, t]]), int(ch_cols[c, t]),
                                      int(v[f, c, t]), int(expected[f, c, t])))
    return res


def report(res, label=""):
    print("=" * 78)
    print(label)
    if res.get("empty"):
        print("no non-zero tiles found")
        return
    print("frames: %d  samples checked: %d  ramp step: %d (%.1f%% of diffs)" %
          (res["frames"], res["samples"], res["step"], 100 * res["step_frac"]))
    unlocked, errs = [], res["errors"]
    for (half, link, slot), t in sorted(res["tiles"].items()):
        n_unl = int((~t["locked"]).sum())
        if n_unl:
            unlocked.append((half, link, slot, n_unl, t["locked"].size))
    # unlocked channels
    by_link = {}
    for half, link, slot, n, tot in unlocked:
        by_link.setdefault((half, link), [0, 0])
        by_link[(half, link)][0] += n
        by_link[(half, link)][1] += tot
    if by_link:
        print("\nChannels NOT following the ramp (lock < %.0f%%; discontinuity, dropped sample, masked/unconnected, or ramp off):" % (100 * LOCK_MIN))
        for (half, link), (n, tot) in sorted(by_link.items()):
            tag = " (masked/not connected)" if link in MASKED_LINKS else ""
            print("  tile_id %3d (half %d link %2d): %d of %d channel-tiles%s" % (half * 128 + link, half, link, n, tot, tag))
    print("\nRamp deviations on locked channels: %d (%.3g per sample)" % (len(errs), len(errs) / max(1, res["samples"])))
    if not errs:
        return
    a = np.array(errs, dtype=np.int64)       # frame, half, link, slot, ch, t, row, col, got, exp
    xor = a[:, 8] ^ a[:, 9]
    single = (xor & (xor - 1)) == 0
    print("  single-bit XOR: %d (%.1f%%)" % (single.sum(), 100 * single.mean()))
    print("  flipped bits (per error, all bits of XOR):")
    for b in range(12):
        m = (xor >> b) & 1
        if m.any():
            up = int(((a[:, 9] >> b) & 1)[m == 1].tolist().count(0))
            print("    bit %2d: %6d   (expected 0 -> got 1: %d, expected 1 -> got 0: %d)" % (b, m.sum(), up, int(m.sum()) - up))
    d = (a[:, 8] - a[:, 9] + 2048) % 4096 - 2048
    vals, cnts = np.unique(d, return_counts=True)
    o = np.argsort(-cnts)[:10]
    print("  most common error values (got - expected): " + ", ".join("%+d x%d" % (vals[i], cnts[i]) for i in o))
    for name, k in (("tile_id", None), ("link/lane/channel", None)):
        pass
    tid = a[:, 1] * 128 + a[:, 2]
    print("  by tile_id (top 10):", ", ".join("%d: %d" % (u, c) for u, c in sorted(zip(*np.unique(tid, return_counts=True)), key=lambda z: -z[1])[:10]))
    lane = a[:, 4] // 4
    key = tid * 100 + lane * 10 + (a[:, 4] % 4)
    u, c = np.unique(key, return_counts=True)
    print("  by tile_id/lane/ch (top 10):", ", ".join("%d/%s/%d: %d" % (k // 100, "AB"[(k % 100) // 10], k % 10, n)
                                                       for k, n in sorted(zip(u, c), key=lambda z: -z[1])[:10]))
    u, c = np.unique(a[:, 7], return_counts=True)
    print("  by frame column (top 10):", ", ".join("%d: %d" % (k, n) for k, n in sorted(zip(u, c), key=lambda z: -z[1])[:10]))
    u, c = np.unique(a[:, 0], return_counts=True)
    print("  by frame index (top 10):", ", ".join("%d: %d" % (k, n) for k, n in sorted(zip(u, c), key=lambda z: -z[1])[:10]))
    ph = a[:, 5] % 3
    print("  error position t%3: " + ", ".join("%d: %d" % (k, (ph == k).sum()) for k in range(3)) +
          "   t%16 (k): " + ", ".join("%d" % ((a[:, 5] % 16) == k).sum() for k in range(16)))


def write_csv(path, errs):
    with open(path, "w") as f:
        f.write("frame,half,link,slot,adc_ch,t,frame_row,frame_col,got,expected,xor\n")
        for e in errs:
            f.write(",".join(str(x) for x in e) + ",%d\n" % (e[8] ^ e[9]))


# ----------------------------------------------------------------------------------------------- self test
def _rtl_packet(link, chan, row_words=16):
    """Independent re-implementation of jesd204b_build_tile ordering: chan[8,512] -> packet [32,128]."""
    out = np.zeros((32, 128), dtype=np.int64)
    for r in range(32):
        adcrow = np.zeros(128, dtype=np.int64)
        for i in range(8):
            for k in range(16):
                adcrow[16 * i + k] = chan[i, 16 * r + k]               # shift register after 16 valid cycles
        if link >= 6:
            xfer = adcrow
        else:
            xfer = np.zeros(128, dtype=np.int64)
            for i in range(8):
                for j in range(4):
                    xfer[i * 4 + j * 32: i * 4 + j * 32 + 4] = adcrow[i * 16 + j * 4: i * 16 + j * 4 + 4]
        out[r] = xfer
    return out


def selftest():
    rng = np.random.RandomState(1)
    F = 3
    step = 1
    stream = np.zeros((F, H, W), dtype=np.int64)
    injected = set()
    links = [0, 3, 5, 6, 12, 21]
    for half in (0, 1):
        for link in links:
            for slot in range(16):
                rows, cols = tile_geometry(half, link, slot)
                for f in range(F):
                    chan = np.zeros((8, 512), dtype=np.int64)
                    for i in range(8):
                        chan[i] = (rng.randint(0, 4096) + step * np.arange(512)) & 0xFFF
                    for _ in range(2):
                        i, t, b = rng.randint(0, 8), rng.randint(0, 512), rng.choice([8, 9, 10])
                        chan[i, t] ^= (1 << b)
                        injected.add((f, half, link, slot, i, t))
                    p = _rtl_packet(link, chan)
                    tile = p.reshape(-1) if link < 6 else p
                    if link < 6:                                         # receiver tile = 128 rows x 32 cols row-major
                        r_, c_ = rows.reshape(-1), cols.reshape(-1)
                        stream[f, r_, c_] = tile
                    else:
                        stream[f, rows, cols] = tile
    frames = np.zeros_like(stream)
    frames[:, ORIENT, :] = stream                                       # receiver permutation
    frames = np.where(frames >= 2048, frames - 4096, frames).astype(np.int16)   # sign-extended 12-bit
    res = analyse_frames(frames, step=None)
    found = {(e[0], e[1], e[2], e[3], e[4], e[5]) for e in res["errors"]}
    ok = found == injected
    print("selftest: injected %d, found %d, exact match: %s, step=%d" % (len(injected), len(found), ok, res["step"]))
    if not ok:
        print("  missing:", sorted(injected - found)[:5], " extra:", sorted(found - injected)[:5])
    unl = sum(int((~t["locked"]).sum()) for t in res["tiles"].values())
    print("selftest: unlocked channel-tiles: %d (expected 0)" % unl)
    return 0 if ok and unl == 0 else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--step", type=int, default=None, help="expected ramp increment per sample (default: auto-detect)")
    ap.add_argument("--csv", help="write every deviation to this CSV")
    ap.add_argument("--zlp-slot-order", default="read_then_row", choices=["read_then_row", "row_then_read"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--chunk", type=int, default=8, help="frames per processing chunk")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.files:
        ap.error("give at least one .h5 file (or --selftest)")
    import h5py
    all_errs = []
    for path in a.files:
        with h5py.File(path, "r") as f:
            key = "frames" if "frames" in f else next(iter(f.keys()))
            ds = f[key]
            stage = ds.attrs.get("processing_stage")
            stage = stage.decode() if isinstance(stage, bytes) else stage
            if stage not in (None, "raw") or ds.dtype.kind == "f":
                print("%s: stage=%s dtype=%s is not a RAW integer burst, skipping" % (path, stage, ds.dtype))
                continue
            print("file:", path, ds.shape, ds.dtype)
            tot = None
            for s in range(0, ds.shape[0], a.chunk):
                res = analyse_frames(ds[s:s + a.chunk].astype(np.int16), step=a.step, zlp_order=a.zlp_slot_order, first_index=s)
                if res.get("empty"):
                    continue
                if tot is None:
                    tot = res
                else:
                    tot["errors"] += res["errors"]
                    tot["samples"] += res["samples"]
                    tot["frames"] += res["frames"]
                    for k, t in res["tiles"].items():
                        o = tot["tiles"].setdefault(k, {"bad": 0, "locked": np.ones((0, 8), bool), "lock": None})
                        o["bad"] += t["bad"]
                        o["locked"] = np.concatenate([o["locked"], t["locked"]])
            if tot is None:
                print("no non-zero tiles")
                continue
            report(tot, path)
            all_errs += tot["errors"]
    if a.csv:
        write_csv(a.csv, all_errs)
        print("wrote", a.csv, len(all_errs), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
