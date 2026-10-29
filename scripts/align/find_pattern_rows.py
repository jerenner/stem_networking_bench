#!/usr/bin/env python3
"""Find the sensor pattern row of every FPGA link in a raw burst, in FPGA data order (exploratory, 2026-10-29).

Run on the RX host from the repository root:
  python3 -m scripts.align.find_pattern_rows <raw burst .h5> [--frames 32]

1. Average the complete frames (all available pieces present, as in take_dark_from_bursts).
2. Undo the receiver's fixed row flips (rows 32..511 and 992..1023 mirrored) if the burst is tagged, giving each half
   in FPGA data order: half row r = data row r of that board (CORE: 16 samples per channel per row; ZLP: 4).
3. Per board half and link column block (receiver placement: ZLP link l, read pass p -> cols p*192 + l*32, 32 wide;
   CORE link l -> cols 768 + (l-6)*128, 128 wide), score each row for the pattern: 4 columns high / 4 low across the
   row = the period-8 Fourier component across columns, relative to the row's own spread.
4. Report the best row per block, its runner-up, and the baseline step of the following 31 rows (meta + 30 BLR)
   against the imaging rows (--rows).
5. Sample-accurate start per link (default): per ADC channel the time stream is row-major over the channel's columns
   (CORE 16, ZLP 4 per row); the meta + BLR rows sit far below the imaging level, so the first sample of a long low
   run marks the end of the pattern row: pattern start = that sample - one row (CORE 16, ZLP 4 samples).
   In the data stream the pattern comes first on BOTH boards, so the target is sample 0; the report gives the
   offset from it (signed, mod 8192 for CORE, mod 2048 for ZLP) and the coarse value that would cancel it.
"""
from __future__ import annotations

import argparse

import numpy as np

ROWS, HALF, ZLP_COLS = 1024, 512, 768


def unflip(frame: np.ndarray, flips: tuple[bool, bool]) -> np.ndarray:
    out = frame.copy()
    if flips[0]:
        out[32:512] = frame[32:512][::-1]
    if flips[1]:
        out[992:1024] = frame[992:1024][::-1]
    return out


def blocks():
    for half, board in ((0, "master"), (1, "slave")):
        for link in range(30):
            if link < 6:
                for read in range(4):
                    c0 = read * 192 + link * 32
                    yield board, half, f"ZLP l{link:02d} p{read}", c0, 32
            else:
                yield board, half, f"CORE l{link:02d}", ZLP_COLS + (link - 6) * 128, 128


def pattern_score(rows: np.ndarray) -> np.ndarray:
    """Period-8 component magnitude across columns / column std, per row."""
    n = rows.shape[1] // 8 * 8
    x = rows[:, :n] - rows[:, :n].mean(axis=1, keepdims=True)
    k = n // 8
    amp = np.abs(np.fft.rfft(x, axis=1)[:, k]) * 2 / n
    return amp / (x.std(axis=1) + 1e-6)


def channel_streams(half_frame: np.ndarray, per: int) -> np.ndarray:
    """rows x (8 * per) block -> 8 channels x (rows * per) samples in time order."""
    rows = half_frame.shape[0]
    return half_frame.reshape(rows, 8, per).transpose(1, 0, 2).reshape(8, rows * per)


def pattern_start(half_frame: np.ndarray, per: int, low_rows: int = 20):
    """Sample where the pattern row starts, from the edge into the low meta + BLR block; (start, step) or (None, step)."""
    x = np.median(channel_streams(half_frame, per), axis=0)
    lo, hi = np.percentile(x, 5), np.median(x)
    below = x < (lo + hi) / 2
    run = low_rows * per
    for t in range(len(x)):
        if below[t] and below[t:t + run].mean() > 0.95:
            return t - per, float(hi - lo)
    return None, float(hi - lo)


def signed(v: int, period: int) -> int:
    v %= period
    return v - period if v > period // 2 else v


def report_starts(frame: np.ndarray) -> None:
    for half, board in ((0, "master"), (1, "slave")):
        h = frame[half * HALF:(half + 1) * HALF]
        core = []
        for link in range(6, 30):
            block = h[:, ZLP_COLS + (link - 6) * 128:ZLP_COLS + (link - 5) * 128]
            if block.any():
                core.append((link, *pattern_start(block, 16)))
        zlp = [(link, *pattern_start(h[:, link * 32:(link + 1) * 32], 4)) for link in range(6)]
        good = [s for _, s, _ in core if s is not None]
        if not good:
            print(f"{board}: no CORE pattern edge found")
            continue
        med = int(np.median(good))
        off = signed(med, 8192)
        print(f"{board}: CORE pattern start median {med} -> offset {off:+d} samples ({off / 16:+.2f} rows); "
              f"coarse to cancel: {off % 8192}")
        print("   CORE per link (offset from target): " + " ".join(
            f"l{l}:{signed(s, 8192):+d}" if s is not None else f"l{l}:-" for l, s, _ in core))
        print("   ZLP per link (mod 2048, step counts): " + " ".join(
            f"l{l}:{signed(s, 2048):+d}({st:.0f})" if s is not None else f"l{l}:-({st:.0f})" for l, s, st in zlp))


def main() -> None:
    import h5py

    ap = argparse.ArgumentParser()
    ap.add_argument("burst")
    ap.add_argument("--dataset", default="/frames")
    ap.add_argument("--frames", type=int, default=32)
    ap.add_argument("--rows", action="store_true", help="also print the per-block row scores (exploratory)")
    o = ap.parse_args()
    with h5py.File(o.burst, "r") as f:
        ds = f[o.dataset]
        flips = (bool(ds.attrs.get("flip_top_imaging_rows", 0)), bool(ds.attrs.get("flip_bottom_reference_rows", 0)))
        cov = np.array([(ds[i] != 0).mean() for i in range(ds.shape[0])])
        sel = np.flatnonzero(cov >= cov.max() - 0.002)[: o.frames]
        mean = np.mean([ds[int(i)].astype(np.float32) for i in sel], axis=0)
        first = int(ds.attrs.get("first_frame", -1))
    print(f"{o.burst}: first_frame {first}, {len(sel)} complete frames averaged, coverage {cov.max():.3f}, "
          f"flips undone {flips}")
    frame = unflip(mean, flips)
    report_starts(frame)
    if not o.rows:
        return
    for board, half, name, c0, width in blocks():
        h = frame[half * HALF:(half + 1) * HALF, c0:c0 + width]
        if not h.any():
            continue
        s = pattern_score(h)
        order = np.argsort(s)[::-1]
        best, second = int(order[0]), int(order[1])
        ref = h[(best + 1) % HALF:(best + 32) % HALF if best + 32 <= HALF else HALF].mean() if best < HALF - 1 else np.nan
        img_rows = np.r_[0:best, min(best + 32, HALF):HALF]
        img = h[img_rows].mean() if len(img_rows) else np.nan
        print(f"{board:6s} {name:12s} pattern row {best:3d} (score {s[best]:.2f}; next {second:3d} {s[second]:.2f})"
              f"  ref-block mean {ref:8.1f}  imaging mean {img:8.1f}")


if __name__ == "__main__":
    main()
