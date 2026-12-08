#!/usr/bin/env python3
"""Apply a receiver-frame column map to raw receiver frames (the ZLP is NOT collapsed unless asked).

A receiver frame is 1024 rows x 3840 columns (detector_row_layout_version 2, as stored in the burst files: /frames).
Columns 0..767 are the four ZLP read passes of 192 columns, 768..3839 the CORE. The map (site/maps/*_receiver.json) gives
    out[:, i] = in[:, columns[i]]          (a permutation of 0..3839)
then every output column j in row_ops.V is flipped top-bottom (all 1024 rows). The result keeps the four ZLP passes
separate (output columns 0..767 = 4 passes of 192 in the displayed ZLP arrangement) and has the CORE in display order
(output columns 768..3839 = GUI display columns 192..3263). --collapse-zlp averages the four passes and gives the GUI's
3264-wide frame instead.

usage:
  apply_receiver_map.py INPUT OUTPUT [--map MAP.json] [--dataset /frames] [--frames START:STOP] [--mean] [--collapse-zlp]
  apply_receiver_map.py --selftest [--map MAP.json]

  INPUT   .h5 burst file (dataset /frames, shape (n,1024,3840) or (1024,3840)), .npy, or .tif/.tiff (needs tifffile or imageio)
  OUTPUT  .npy | .h5 (dataset /frames, attrs: map name, collapse flag) | .tif/.tiff (needs tifffile or imageio)
  --map   default: sensor_column_map_10c-site1-H4_receiver.json next to this script (latest candidate)
  --frames  e.g. 0:128 (default all)   --mean  average the selected frames (float32 result)
examples:
  python3 apply_receiver_map.py stem_burst_rx0_5_raw.h5 mapped.npy --mean
  python3 apply_receiver_map.py stem_burst_rx0_5_raw.h5 mapped.h5 --frames 0:32
  python3 apply_receiver_map.py stem_burst_rx0_5_raw.h5 gui_like.tif --mean --collapse-zlp
Only numpy is required (h5py / tifffile / imageio for those formats).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP = os.path.join(HERE, "sensor_column_map_10c-site1-H4_receiver.json")
ROWS, COLS, ZLP_PASSES, ZLP_W = 1024, 3840, 4, 192


def load_map(path):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    cols = np.asarray(m["columns"], dtype=np.int64)
    v = np.asarray(m.get("row_ops", {}).get("V", []), dtype=np.int64)
    if cols.shape != (COLS,) or not np.array_equal(np.sort(cols), np.arange(COLS)):
        raise ValueError(f"{path}: 'columns' is not a permutation of 0..{COLS - 1}")
    if len(v) and (v.min() < 0 or v.max() >= COLS):
        raise ValueError(f"{path}: row_ops.V out of range")
    return m, cols, v


def apply_map(frame, cols, v):
    """frame (rows, 3840) -> mapped frame, ZLP passes kept separate."""
    if frame.shape[-1] != COLS:
        raise ValueError(f"expected {COLS} columns, got shape {frame.shape}")
    out = frame[..., cols]                       # fancy indexing: a copy
    if len(v):
        out[..., v] = out[..., ::-1, :][..., v]  # flip all rows of the V columns (rows are axis -2)
    return out


def collapse_zlp(out):
    """GUI-equivalent: mean of the four ZLP passes (-> 192 columns) followed by the CORE: width 3264, float32."""
    zlp = out[..., :ZLP_PASSES * ZLP_W].reshape(out.shape[:-1] + (ZLP_PASSES, ZLP_W)).astype(np.float32).mean(axis=-2)
    return np.concatenate([zlp, out[..., ZLP_PASSES * ZLP_W:].astype(np.float32)], axis=-1)


def selftest(map_path):
    """Check the permutation and that map + collapse equals the GUI's own column-map logic on random data."""
    m, cols, v = load_map(map_path)
    name = m.get("name", "").replace("-receiver", "")
    gui_path = os.path.join(HERE, "..", "..", "cpp_daqiri", "gui", "sensor_column_map.json")
    rng = np.random.default_rng(1)
    frame = rng.integers(-2048, 2048, size=(ROWS, COLS)).astype(np.float64)
    mapped = apply_map(frame, cols, v)
    assert mapped.shape == (ROWS, COLS)
    # flips are exact: V columns reversed, others not
    j = int(v[0]) if len(v) else 0
    assert np.array_equal(mapped[:, j], frame[::-1, cols[j]] if len(v) else frame[:, cols[j]])
    if os.path.exists(gui_path) and name in json.load(open(gui_path)):
        g = json.load(open(gui_path))[name]
        img = frame.copy()
        img[:, :ZLP_W] = img[:, :ZLP_PASSES * ZLP_W].reshape(ROWS, ZLP_PASSES, ZLP_W).mean(axis=1)
        ref = img[:, np.array(g["columns"])]
        gv = np.array(g["row_ops"]["V"])
        ref[:, gv] = ref[::-1, gv]
        got = collapse_zlp(mapped)
        assert got.shape == ref.shape, (got.shape, ref.shape)
        assert np.allclose(got, ref, atol=1e-4), "collapsed result differs from the GUI map"
        print(f"selftest OK: {name}: permutation valid, {len(v)} row-flipped columns, collapsed result equals the GUI map '{name}'")
    else:
        print(f"selftest OK (no GUI entry '{name}' found to compare): permutation valid, {len(v)} row-flipped columns")


def read_frames(path, dataset, sel):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".h5", ".hdf5"):
        import h5py
        f = h5py.File(path, "r")
        ds = f[dataset]
        if ds.ndim == 2:
            return f, ds[()][None]
        return f, ds[sel]
    if ext == ".npy":
        a = np.load(path, mmap_mode="r")
    elif ext in (".tif", ".tiff"):
        try:
            import tifffile
            a = tifffile.imread(path)
        except ImportError:
            import imageio
            a = imageio.volread(path)
    else:
        raise ValueError("input must be .h5, .npy or .tif")
    a = np.asarray(a)
    a = a[None] if a.ndim == 2 else a
    return None, a[sel]


def write_out(path, arr, meta):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, arr)
    elif ext in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "w") as f:
            d = f.create_dataset("/frames", data=arr, compression="gzip", compression_opts=1)
            for k, val in meta.items():
                d.attrs[k] = val
    elif ext in (".tif", ".tiff"):
        a = arr[0] if arr.shape[0] == 1 else arr
        try:
            import tifffile
            tifffile.imwrite(path, a)
        except ImportError:
            import imageio
            (imageio.imwrite if a.ndim == 2 else imageio.volwrite)(path, a)
    else:
        raise ValueError("output must be .npy, .h5 or .tif")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="?")
    ap.add_argument("output", nargs="?")
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--dataset", default="/frames")
    ap.add_argument("--frames", default=":", help="START:STOP of the frames to use (default all)")
    ap.add_argument("--mean", action="store_true", help="average the selected frames")
    ap.add_argument("--collapse-zlp", action="store_true", help="average the 4 ZLP passes: GUI-like 3264-wide frame")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest(a.map)
        return
    if not a.input or not a.output:
        ap.error("INPUT and OUTPUT are required (or --selftest)")
    m, cols, v = load_map(a.map)
    s0, _, s1 = a.frames.partition(":")
    sel = slice(int(s0) if s0 else None, int(s1) if s1 else None)
    handle, frames = read_frames(a.input, a.dataset, sel)
    n = frames.shape[0]
    if a.mean:
        acc = None
        for i in range(n):
            fr = apply_map(np.asarray(frames[i]), cols, v).astype(np.float64)
            acc = fr if acc is None else acc + fr
        out = (acc / n).astype(np.float32)[None]
        if a.collapse_zlp:
            out = collapse_zlp(out)
    else:
        out = np.stack([apply_map(np.asarray(frames[i]), cols, v) for i in range(n)])
        if a.collapse_zlp:
            out = np.stack([collapse_zlp(o) for o in out])
    if handle is not None:
        handle.close()
    write_out(a.output, out, {"column_map": m.get("name", ""), "zlp_collapsed": int(a.collapse_zlp),
                              "averaged_frames": int(n) if a.mean else 1, "source": os.path.basename(a.input)})
    print(f"{a.input}: {n} frame(s) -> {a.output} shape {out.shape} dtype {out.dtype} map {m.get('name')} "
          f"({'ZLP collapsed' if a.collapse_zlp else 'ZLP passes kept separate: columns 0..767 = 4 x 192'})")


if __name__ == "__main__":
    main()
