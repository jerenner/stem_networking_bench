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
6. Pattern-row signature (--deskew, the method for fine alignment): the pattern row is 4 columns high / 4 low.
   CORE (16 columns per channel): each channel's stream holds +4 -4 +4 -4 over the 16 samples of the row. A plain
   correlation also fires on the large steps into the meta/BLR rows, so the score at t uses the 4-sample block
   means B0..B3 from t and requires a full alternation starting HIGH (the row starts with its 4 high columns, which
   also rejects "last imaging row, H, L, H" 4 samples early): min(B0-B1, B2-B1, B2-B3) when all three are positive,
   else 0; summed over the 8 channels, best sample = pattern start.
   ZLP (4 columns per channel): neighbouring channels alternate high/low -> correlate the even-minus-odd channel
   difference with a 4-sample box. Only full overlap reaches the peak, so the position is sample-exact; the ratio
   to the runner-up (outside +-2 samples) is the confidence. Proposed deskew per link (deskew d moves a link EARLIER by
   d samples, measured 2026-10-29): intrinsic offset = offset + d_now (the link at deskew 0); m = most negative
   intrinsic offset of the board; d_new = intrinsic - m (smallest values that line all links up at m); then a
   board coarse of (8192 + m) mod 8192 moves every link to 0.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

ROWS, HALF, ZLP_COLS = 1024, 512, 768


def unflip(frame: np.ndarray, flips: tuple[bool, bool], layout_version: int = 1) -> np.ndarray:
    """Receiver frame -> each half in FPGA data order (half row d = data row d of that board).

    Version 1 (cd5d807): rows 32..511 and 992..1023 mirrored. Version 2 (e9eed50): top unchanged;
    bottom data rows 0..31 at rows 1023..992, data rows 32..511 at rows 512..991.
    """
    out = frame.copy()
    if flips[0]:
        out[32:512] = frame[32:512][::-1]
    if flips[1] and layout_version == 1:
        out[992:1024] = frame[992:1024][::-1]
    elif flips[1]:
        out[512:544] = frame[992:1024][::-1]
        out[544:1024] = frame[512:992]
    return out


def _fnv1a64(col: np.ndarray, vflip: np.ndarray) -> int:
    """Same fingerprint as the receiver (stem_sensor_remap.h) and scripts/make_receiver_remap.py."""
    h = 1469598103934665603
    for byte in np.asarray(col, dtype="<u2").tobytes() + np.asarray(vflip, dtype=np.uint8).tobytes():
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def load_sensor_remap(attr, burst_path: str, tables_path: str | None = None):
    """(col, flipped_columns, name) of the sensor remap the receiver applied to this burst, or None if it did not remap.

    attr = the burst's 'sensor_remap' attribute (JSON text). The tables come from --remap-tables, else from sensor_remaps.json
    next to the burst archive (<darks>/sensor_remaps.json, the file the receiver loaded), else from the repository
    (cpp_daqiri/configs). The fingerprint stored in the burst must match the tables, otherwise the order cannot be undone safely."""
    if attr is None:
        return None
    text = attr.decode() if isinstance(attr, bytes) else str(attr)
    try:
        info = json.loads(text)
    except ValueError:
        return None
    if not info.get("enabled"):
        return None
    name = info["name"]
    here = os.path.dirname(os.path.abspath(burst_path))
    candidates = [tables_path] if tables_path else []
    candidates += [os.path.join(os.path.dirname(here), "sensor_remaps.json"), os.path.join(here, "sensor_remaps.json"),
                   os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cpp_daqiri", "configs", "sensor_remaps.json")]
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path) as handle:
                entry = json.load(handle).get("maps", {}).get(name)
            if entry is None:
                continue
            col = np.array(entry["col"], dtype=int)
            vflip = np.zeros(len(col), dtype=bool)
            vflip[entry["vflip"]] = True
            if "hash" in info and f"{_fnv1a64(col, vflip):016x}" != info["hash"]:
                raise ValueError(f"sensor map '{name}': the tables in {path} do not match the burst (hash {info['hash']})")
            return col, np.flatnonzero(vflip), name
    raise ValueError(f"burst was taken with sensor map '{name}' but no sensor_remaps.json with that map was found "
                     f"(use --remap-tables); looked in {[c for c in candidates if c]}")


def unmap_to_native(frame: np.ndarray, col: np.ndarray, flipped: np.ndarray) -> np.ndarray:
    """Undo the receiver's sensor remap (vertical flip of the flipped columns, then the column permutation): sensor order -> the
    native receiver order (columns as the FPGA tiles place them, rows already oriented) that the link analysis below assumes."""
    out = frame.copy()
    out[:, flipped] = frame[::-1, flipped]
    return out[:, col]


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


CORE_TEMPLATE = np.repeat([1.0, -1.0, 1.0, -1.0], 4)
ZLP_TEMPLATE = np.ones(4)


def correlate(x: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Correlation of x (cyclic, one frame) with template starting at every sample."""
    n = len(x)
    xx = np.concatenate([x, x[:len(template) - 1]])
    return np.array([xx[t:t + len(template)] @ template for t in range(n)])


def alternation_score(x: np.ndarray) -> np.ndarray:
    """Per start sample: smallest of the 3 alternating 4-sample block-mean differences (0 if not alternating)."""
    n = len(x)
    xx = np.concatenate([x, x[:16]])
    block = np.convolve(xx, np.ones(4) / 4, mode="valid")[:n + 12]  # block[t] = mean x[t..t+3]
    d1 = block[0:n] - block[4:n + 4]
    d2 = block[4:n + 4] - block[8:n + 8]
    d3 = block[8:n + 8] - block[12:n + 12]
    high_first = (d1 > 0) & (d2 < 0) & (d3 > 0)
    return np.where(high_first, np.minimum(np.minimum(d1, -d2), d3), 0.0)


def pattern_position(half_frame: np.ndarray, per: int):
    """(start sample, sign, confidence) of the pattern row in one link block; per = columns per channel (16 or 4)."""
    ch = channel_streams(half_frame, per)
    ch = ch - np.median(ch, axis=1, keepdims=True)
    if per == 16:
        score = np.sum([alternation_score(c) for c in ch], axis=0)
        sign = None
    else:
        diff = ch[0::2].mean(axis=0) - ch[1::2].mean(axis=0)
        corr = correlate(diff, ZLP_TEMPLATE)
        score = np.abs(corr)
    best = int(np.argmax(score))
    if per != 16:
        sign = "even-high" if corr[best] > 0 else "odd-high"
    n = len(score)
    far = np.ones(n, bool)
    far[[(best + k) % n for k in range(-2, 3)]] = False
    return best, sign, float(score[best] / (score[far].max() + 1e-9))


def link_blocks(frame: np.ndarray, half: int):
    h = frame[half * HALF:(half + 1) * HALF]
    for link in range(30):
        if link < 6:
            block = h[:, link * 32:(link + 1) * 32]  # read pass 0 (all 4 passes carry the same data)
            per, period = 4, 2048
        else:
            block = h[:, ZLP_COLS + (link - 6) * 128:ZLP_COLS + (link - 5) * 128]
            per, period = 16, 8192
        if block.any():
            yield link, block, per, period


def measure_links(frame: np.ndarray, half: int) -> list[tuple]:
    """(link, offset, sign, confidence, edge) per link present in one half; offsets signed mod the link period."""
    rows = []
    for link, block, per, period in link_blocks(frame, half):
        start, sign, conf = pattern_position(block, per)
        edge, _ = pattern_start(block, per)
        rows.append((link, signed(start, period), sign, conf, None if edge is None else signed(edge, period)))
    return rows


def report_deskew(frame: np.ndarray, deskew_now: dict | None, min_confidence: float) -> None:
    for half, board in ((0, "master"), (1, "slave")):
        rows = measure_links(frame, half)
        ok = [r for r in rows if r[3] >= min_confidence]
        print(f"{board}: pattern-row positions (offset from sample 0; confidence = peak / runner-up; edge = BLR cross-check)")
        for link, off, sign, conf, edge in rows:
            kind = "ZLP " if link < 6 else "CORE"
            flag = "" if conf >= min_confidence else "  LOW CONFIDENCE - not used"
            print(f"   {kind} l{link:02d}: {off:+4d}  conf {conf:4.2f}  edge {edge if edge is not None else '-':>4}"
                  f"{'  ' + sign if sign else ''}{flag}")
        if not ok:
            continue
        now = deskew_now[board] if deskew_now is not None else [0] * 30
        intrinsic = {r[0]: r[1] + now[r[0]] for r in ok}
        m = min(intrinsic.values())
        print(f"   most negative intrinsic offset {m:+d} -> after deskew, board coarse {(8192 + m) % 8192}")
        if deskew_now is not None:
            new = {link: v - m for link, v in intrinsic.items()}
            bad = {l: d for l, d in new.items() if not 0 <= d <= 63}
            print("   proposed deskew (now -> new): " + " ".join(
                f"l{l}:{deskew_now[board][l]}->{d}" for l, d in sorted(new.items())) + (f"  OUT OF RANGE {bad}" if bad else ""))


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
    ap.add_argument("--deskew", action="store_true", help="pattern-row signature per link + proposed fine deskew")
    ap.add_argument("--deskew-now", help="current deskew as JSON {\"master\": [30 values], \"slave\": [30 values]}")
    ap.add_argument("--min-confidence", type=float, default=1.5)
    ap.add_argument("--remap-tables", help="sensor_remaps.json to undo the receiver's sensor remap (default: found automatically)")
    ap.add_argument("--boards", default="master,slave",
                    help="boards to measure with --json (master-only operation: --boards master)")
    ap.add_argument("--json", action="store_true",
                    help="print one JSON line with the per-link measurement (for the GUI alignment)")
    o = ap.parse_args()
    with h5py.File(o.burst, "r") as f:
        ds = f[o.dataset]
        flips = (bool(ds.attrs.get("flip_top_imaging_rows", 0)), bool(ds.attrs.get("flip_bottom_reference_rows", 0)))
        layout = int(ds.attrs.get("detector_row_layout_version", 1))
        cov = np.array([(ds[i] != 0).mean() for i in range(ds.shape[0])])
        sel = np.flatnonzero(cov >= cov.max() - 0.002)[: o.frames]
        mean = np.mean([ds[int(i)].astype(np.float32) for i in sel], axis=0)
        first = int(ds.attrs.get("first_frame", -1))
        remap_attr = ds.attrs.get("sensor_remap")
    remap = load_sensor_remap(remap_attr, o.burst, o.remap_tables)
    if remap is not None:  # the link blocks below are in native column order: undo the receiver's remap first
        mean = unmap_to_native(mean, remap[0], remap[1])
    if not o.json:
        print(f"{o.burst}: first_frame {first}, {len(sel)} complete frames averaged, coverage {cov.max():.3f}, "
              f"flips undone {flips}, layout v{layout}, sensor map undone: {remap[2] if remap else 'none (native order)'}")
    frame = unflip(mean, flips, layout)
    if o.json:
        import json

        boards = {board: [{"link": link, "pos": off, "period": 2048 if link < 6 else 8192, "sign": sign,
                           "conf": round(conf, 3), "edge": edge}
                          for link, off, sign, conf, edge in measure_links(frame, half)]
                  for half, board in ((0, "master"), (1, "slave")) if board in o.boards.split(",")}
        print(json.dumps({"ok": True, "burst": o.burst, "first_frame": first, "frames": len(sel),
                          "coverage": round(float(cov.max()), 4), "boards": boards}))
        return
    if o.deskew:
        import json

        report_deskew(frame, json.loads(o.deskew_now) if o.deskew_now else None, o.min_confidence)
        return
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
