"""READ-ONLY (runs ON igx-daq2): is the pattern row ONE unbroken up-down square wave across the whole row in SENSOR order?

The ADCs output a digital pattern row (4 columns high, 4 low, period 8) as the first data row of every link. With the sensor remap
applied by the receiver, the burst is in sensor order and, once the links are ALIGNED (Align frames), that row must form a single regular
square wave over all 3840 columns. For the vertically flipped columns the pattern row is row 1023 instead of row 0. Any break in the
alternation marks a column block that the map puts in the wrong place (or a link that is not aligned). Independent of any dark.
usage: python pattern_row_check.py TABLES.json BURST_FILE [BURST_FILE ...]    (burst must carry the sensor_remap attribute)
"""
import json
import sys

import h5py
import numpy as np

W = 3840


def load_flipped(tables_path, name):
    entry = json.load(open(tables_path))["maps"][name]
    flipped = np.zeros(W, dtype=bool)
    flipped[entry["vflip"]] = True
    return flipped


def mean_frame(path, frames=32):
    with h5py.File(path, "r") as f:
        ds = f["frames"] if "frames" in f else f[next(iter(f.keys()))]
        raw = ds.attrs.get("sensor_remap")
        info = json.loads(raw.decode() if isinstance(raw, bytes) else raw) if raw is not None else None
        cov = np.array([(ds[i] != 0).mean() for i in range(ds.shape[0])])
        sel = np.flatnonzero(cov >= cov.max() - 0.002)[:frames]
        mean = np.mean([ds[int(i)].astype(np.float64) for i in sel], axis=0)
    return mean, info, len(sel), float(cov.max())


def check(path, tables):
    mean, info, used, coverage = mean_frame(path)
    print(f"\nburst {path}\n  frames averaged {used}, coverage {coverage:.3f}, sensor map {info.get('name') if info else 'none'}")
    if not info or not info.get("enabled"):
        print("  burst is in NATIVE order: this check needs a burst taken under a sensor map")
        return
    flipped = load_flipped(tables, info["name"])
    pattern = np.where(flipped, mean[1023], mean[0])            # the pattern row of every column in sensor order
    present = pattern != 0
    print(f"  columns with data: {int(present.sum())} of {W} ({int(flipped.sum())} flipped columns read at row 1023)")
    vals = pattern[present]
    lo, hi = np.percentile(vals, 5), np.percentile(vals, 95)
    print(f"  pattern levels: low about {lo:.0f}, high about {hi:.0f}")
    if hi - lo < 8:
        print("  no pattern amplitude found (is the camera output the pattern row? beam/ADC state?)")
        return
    high = pattern > (lo + hi) / 2
    cols = np.arange(W)
    best = None
    for phase in range(8):
        expect = ((cols - phase) % 8) < 4
        agree = (high == expect) & present
        if best is None or agree.sum() > best[1].sum():
            best = (phase, agree, expect)
    phase, agree, expect = best
    total = int(agree.sum())
    print(f"  best global phase: high where (column - {phase}) mod 8 < 4; {100.0 * total / present.sum():.1f}% of the present columns follow one square wave")
    # strip: one symbol per 128-column chunk: # = 100%, + >= 95%, - below, . = no data
    strip, bad = [], []
    for c0 in range(0, W, 128):
        sl = slice(c0, c0 + 128)
        n = int(present[sl].sum())
        if n == 0:
            strip.append(".")
            continue
        frac = agree[sl].sum() / n
        strip.append("#" if frac == 1.0 else "+" if frac >= 0.95 else "-")
        if frac < 1.0:
            bad.append((c0, n, frac))
    print("  per 128-column chunk (# perfect, + >=95%, - worse, . no data):")
    for k in range(0, len(strip), 15):
        print(f"    cols {k * 128:4d}-{min((k + 15) * 128, W) - 1:4d}  {''.join(strip[k:k + 15])}")
    if not bad:
        print("  RESULT: perfect - the pattern row is one unbroken square wave over every column that has data")
        return
    print("  RESULT: breaks found. Runs of columns that do not follow the wave (first 25):")
    wrong = present & ~agree
    runs, start = [], None
    for c in range(W + 1):
        if c < W and wrong[c]:
            start = c if start is None else start
        elif start is not None:
            runs.append((start, c - 1)); start = None
    for a, b in runs[:25]:
        print(f"    columns {a}-{b} ({b - a + 1} wide){'  [flipped]' if flipped[a:b + 1].all() else ''}")
    print(f"    {len(runs)} runs in total")


def main():
    tables = sys.argv[1]
    for path in sys.argv[2:]:
        check(path, tables)


if __name__ == "__main__":
    main()
