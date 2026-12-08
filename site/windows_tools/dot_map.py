"""READ-ONLY: map the dots found by dot_hunt.py (its --csv output) back to the hardware: half / link (tile column) / slot / ADC channel /
sample position, and look for structure that says WHERE the quantized dot words come from.

Geometry = ramp_check.py (receiver row permutation undone, 8 ADC channels per tile, 1:16 CORE / 1:4 ZLP), so ramp_check.py must be next to it.
For single-frame events (pixels with exactly one dot in a burst) it reports:
  * which half / link / ADC channel / sample position (t%16, t%3) carry the events vs a uniform expectation
  * the dot values (k = (raw+4)>>7, raw = 128*k-4) per ADC channel and per ZLP/CORE
  * do the same pixels light up in different bursts?  (overlap between files vs the chance overlap)
  * time structure: events in the same tile+sample time across channels, runs of adjacent samples in one channel
Frames with an absurd number of events (lost-packet zero-fill, e.g. rx1 frame 4) are dropped first and listed.
usage: python dot_map.py dots.csv [--selftest]"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ramp_check as rc  # noqa: E402

H, W = rc.H, rc.W
NPIX = H * W


def build_maps(zlp_order="read_then_row"):
    """Per stored pixel (row, col): half, link, slot, adc channel, sample index t (0..511). Checks the map is a bijection."""
    half = np.full((H, W), -1, np.int8)
    link = np.zeros((H, W), np.int8)
    slot = np.zeros((H, W), np.int8)
    ch = np.zeros((H, W), np.int8)
    tt = np.zeros((H, W), np.int16)
    seen = np.zeros((H, W), np.int8)
    for h, lk, sl in rc.tiles_for(None):
        rows, cols = rc.tile_geometry(h, lk, sl, zlp_order)
        r = rc.ORIENT[rc.to_channels(rows[None], lk)[0]]            # stored rows  [8,512]
        c = rc.to_channels(cols[None], lk)[0]                        # cols         [8,512]
        half[r, c] = h
        link[r, c] = lk
        slot[r, c] = sl
        ch[r, c] = np.arange(8)[:, None]
        tt[r, c] = np.arange(512)[None, :]
        np.add.at(seen, (r, c), 1)
    if not (seen == 1).all():
        raise RuntimeError("pixel -> tile map is not a bijection (geometry in ramp_check.py changed?)")
    return half, link, slot, ch, tt


def read_csv(path):
    files, cur = [], None
    with open(path) as fh:
        for line in fh:
            if line.startswith("# "):
                cur = {"path": line[2:].strip(), "rows": []}
                files.append(cur)
            elif line.startswith("frame") or not line.strip():
                continue
            else:
                f, r, c, raw, med = line.split(",")[:5]
                cur["rows"].append((int(f), int(r), int(c), int(raw), int(med)))
    for fl in files:
        fl["a"] = np.array(fl["rows"], dtype=np.int64).reshape(-1, 5)
        del fl["rows"]
    return files


def pct(n, d):
    return f"{100.0 * n / max(d, 1):.1f}%"


def hist_line(counts, labels=None, width=12):
    return " ".join(f"{(labels[i] if labels is not None else i)}:{int(c)}" for i, c in enumerate(counts))


def analyse(files, maps):
    half, link, slot, ch, tt = maps
    allev = []
    sets = []
    for fl in files:
        a = fl["a"]
        if len(a) == 0:
            print(f"{os.path.basename(fl['path'])}: no events")
            continue
        nf = int(a[:, 0].max()) + 1
        per_frame = np.bincount(a[:, 0], minlength=nf)
        med = float(np.median(per_frame[per_frame > 0])) if (per_frame > 0).any() else 0.0
        bad = np.nonzero(per_frame > max(1000.0, 10.0 * med))[0]
        keep = ~np.isin(a[:, 0], bad)
        print(f"{os.path.basename(fl['path'])}: {len(a)} single-frame events; median/frame {med:.0f}; dropped frames "
              f"{list(map(int, bad)) or 'none'} ({int((~keep).sum())} events, lost-packet zero fill)")
        a = a[keep]
        a = np.column_stack([a, np.full(len(a), len(sets))])        # file index
        allev.append(a)
        sets.append(np.unique(a[:, 1] * W + a[:, 2]))
    if not allev:
        return
    ev = np.concatenate(allev)
    fr, r, c, raw, medv, fi = (ev[:, i] for i in range(6))
    n = len(ev)
    hf, lk, sl, cc, t = half[r, c].astype(int), link[r, c].astype(int), slot[r, c].astype(int), ch[r, c].astype(int), tt[r, c].astype(int)
    print("\n" + "=" * 78)
    print(f"POOLED: {n} single-frame events in {len(files)} burst file(s)")
    print("-- by half (0 = tile_id 0-29, 1 = tile_id 128-157):", {int(h): pct((hf == h).sum(), n) for h in (0, 1)})
    zlp = lk < 6
    print(f"-- ZLP links 0-5 (cols 0-767; they hold 6/30 = 20% of the pixels): {pct(zlp.sum(), n)}; CORE links 6-29: {pct((~zlp).sum(), n)}")
    for h in (0, 1):
        cnt = np.bincount(lk[hf == h], minlength=30)
        print(f"-- events per link, half {h} (uniform = {int((hf == h).sum()) / 30:.0f}): " + " ".join(f"{i}:{int(v)}" for i, v in enumerate(cnt)))
    tile_cnt = np.bincount(((hf * 30 + lk) * 16 + sl), minlength=960)
    order = np.argsort(-tile_cnt)[:8]
    print("-- busiest tiles (half/link/slot: events; uniform = %.0f): " % (n / 960) +
          ", ".join(f"{int(o) // 480}/{(int(o) // 16) % 30}/{int(o) % 16}: {int(tile_cnt[o])}" for o in order))
    chc = np.bincount(cc, minlength=8)
    print("-- by ADC channel (uniform 12.5% each): " + " ".join(f"ch{i}:{pct(v, n)}" for i, v in enumerate(chc)))
    for name, sel in (("CORE", ~zlp), ("ZLP", zlp)):
        if sel.sum() == 0:
            continue
        cs = np.bincount(cc[sel], minlength=8)
        print(f"   {name} by channel: " + " ".join(f"{pct(v, sel.sum())}" for v in cs))
        k16 = np.bincount(t[sel] % 16, minlength=16)
        print(f"   {name} by t%16 (position inside the 16-sample group; uniform 6.25%): " + " ".join(pct(v, sel.sum()) for v in k16))
        k3 = np.bincount(t[sel] % 3, minlength=3)
        print(f"   {name} by t%3: " + " ".join(pct(v, sel.sum()) for v in k3))
    tb = np.bincount(t // 32, minlength=16)
    print("-- by sample index t in 32-sample bins (t = 16*row + k, i.e. position down the tile; uniform 6.25%): " + " ".join(pct(v, n) for v in tb))
    # values
    sig = (raw & 127) == 124
    print(f"\n-- dot words with the fixed low-7-bit pattern raw = 128k-4: {pct(sig.sum(), n)}")
    k = (raw + 4) >> 7
    vals, cnts = np.unique(raw[sig], return_counts=True)
    top = vals[np.argsort(-cnts)][:8]
    print("   k = (raw+4)/128 by ADC channel (rows = raw value, columns = ch0..7, counts):")
    for v in top:
        m = sig & (raw == v)
        print(f"     raw {int(v):6d} (k={int((v + 4) >> 7):3d}): " + " ".join(f"{int(x):5d}" for x in np.bincount(cc[m], minlength=8)) + f"   total {int(m.sum())}")
    # time structure
    key = (((fr * 2 + hf) * 30 + lk) * 16 + sl) * 512 + t                 # same frame+tile+sample time
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    sizes = np.bincount(cnt, minlength=9)
    exp1 = 1.0
    print(f"\n-- events sharing the same frame + tile + sample time t across channels (group sizes 1..8): " +
          " ".join(f"{i}:{int(sizes[i])}" for i in range(1, min(9, len(sizes)))) + "   (size>1 => several ADC channels hit at one instant)")
    key2 = ((fr * 2 + hf) * 30 + lk) * 16 + sl
    key2 = key2 * 8 + cc
    o = np.lexsort((t, key2))
    k2, t2 = key2[o], t[o]
    same = k2[1:] == k2[:-1]
    gaps = (t2[1:] - t2[:-1])[same]
    if len(gaps):
        g = np.bincount(np.minimum(gaps, 40), minlength=41)
        print(f"-- same frame+tile+channel, gap between successive events in t: n={len(gaps)}; gap 1:{int(g[1])} 2:{int(g[2])} 3:{int(g[3])} 4-15:{int(g[4:16].sum())} "
              f"16:{int(g[16])} >16:{int(g[17:].sum())}")
    else:
        print("-- no two events share frame+tile+channel (isolated in time)")
    print("-- events per frame, per file (variance/mean 1.0 = Poisson, independent events): " +
          " ".join(f"{os.path.basename(fl['path']).replace('stem_burst_', '').replace('_raw.h5', '')}:"
                   f"{(lambda q: q.var() / max(q.mean(), 1e-9))(np.bincount(ev[fi == i][:, 0], minlength=128)[np.bincount(ev[fi == i][:, 0], minlength=128) > 0]):.2f}"
                   for i, fl in enumerate(files) if (fi == i).any()))
    # how are the dots related to the pixel's own level?  (is the dot the next 128k-4 level above/below the median?)
    m = medv
    g = (m + 4) // 128                                   # index of the grid level at or below the median
    dk = ((raw + 4) >> 7) - g                            # dot level minus median level, in grid steps
    print("\n-- dot level minus the median's own grid level, in steps of 128 (0 = same step as the median): " +
          " ".join(f"{d:+d}:{pct((dk == d).sum(), n)}" for d in range(-3, 5)) + f"  other:{pct(((dk < -3) | (dk > 4)).sum(), n)}")
    pos = (m + 4) % 128
    print("-- where the pixel's median sits inside its 128-wide step ((median+4) mod 128, 8 bins of 16; uniform 12.5%): " +
          " ".join(pct(((pos // 16) == b).sum(), n) for b in range(8)))
    for chn in (3, 7):
        sel = cc == chn
        if sel.any():
            print(f"-- channel {chn}: median of the pixel medians {int(np.median(m[sel]))}, dots above median {pct((raw[sel] > m[sel]).sum(), sel.sum())}, "
                  f"below {pct((raw[sel] < m[sel]).sum(), sel.sum())}")
    # overlap across bursts
    if len(sets) > 2:
        px, cn = np.unique(np.concatenate(sets), return_counts=True)
        hist = np.bincount(cn, minlength=len(sets) + 1)[1:]
        p = len(np.concatenate(sets)) / (NPIX * len(sets))
        print(f"\n-- number of bursts (of {len(sets)}) in which a pixel has a dot: " +
              " ".join(f"{i + 1}:{int(v)}" for i, v in enumerate(hist)) +
              f"   (independent random pixels would give mostly 1 and about {NPIX * len(sets) * p * p * (len(sets) - 1) / 2:.0f} twice)")
    if len(sets) > 1:
        print("\n-- same pixel hit in different bursts? (pixels with an event in both files vs the chance overlap)")
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                ov = len(np.intersect1d(sets[i], sets[j]))
                ex = len(sets[i]) * len(sets[j]) / NPIX
                print(f"   {os.path.basename(files[i]['path'])} x {os.path.basename(files[j]['path'])}: overlap {ov}, chance {ex:.0f}"
                      f" ({ov / max(ex, 1e-9):.1f}x chance)")


def selftest():
    maps = build_maps()
    half, link, slot, ch, tt = maps
    rng = np.random.default_rng(3)
    # forward check against ramp_check's own geometry for random tiles
    for _ in range(40):
        h, lk, sl = int(rng.integers(0, 2)), int(rng.integers(0, 30)), int(rng.integers(0, 16))
        rows, cols = rc.tile_geometry(h, lk, sl)
        r = rc.ORIENT[rc.to_channels(rows[None], lk)[0]]
        c = rc.to_channels(cols[None], lk)[0]
        i, j = int(rng.integers(0, 8)), int(rng.integers(0, 512))
        assert (half[r[i, j], c[i, j]], link[r[i, j], c[i, j]], slot[r[i, j], c[i, j]], ch[r[i, j], c[i, j]], tt[r[i, j], c[i, j]]) == (h, lk, sl, i, j)
    print("selftest: pixel -> (half, link, slot, channel, t) map is a bijection and matches ramp_check geometry")
    # synthetic events: channel 3 only, links 8-11, t%16 == 5, value 764 / 252; plus uniform noise events
    sel = (ch == 3) & (link >= 8) & (link <= 11) & (tt % 16 == 5)
    rr, cc = np.nonzero(sel)
    pick = rng.choice(len(rr), 3000, replace=False)
    ev = [(int(rng.integers(0, 128)), int(rr[p]), int(cc[p]), int(rng.choice([764, 252])), 100) for p in pick]
    ev += [(int(rng.integers(0, 128)), int(rng.integers(0, H)), int(rng.integers(0, W)), 508, 100) for _ in range(1000)]
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "dot_map_selftest.csv")
    with open(path, "w") as fh:
        fh.write("frame,row,col,raw,median,delta,xor12hex\n# /x/stem_burst_rx0_0_raw.h5\n")
        fh.writelines(f"{a},{b},{c},{d},{e},{d - e},0\n" for a, b, c, d, e in ev)
    analyse(read_csv(path), maps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--zlp-slot-order", default="read_then_row", choices=["read_then_row", "row_then_read"])
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.csv:
        sys.exit("give the dot_hunt CSV (or --selftest)")
    analyse(read_csv(a.csv), build_maps(a.zlp_slot_order))


if __name__ == "__main__":
    main()
