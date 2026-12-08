"""Convert a receiver burst (HDF5, dataset /frames [F,1024,3840]) to a TIFF with the GUI's build10c column remap.

Sample type is preserved ("proper type"):
  raw burst (int16, two's-complement 12-bit values, -2048..2047) -> signed int16 TIFF (SampleFormat=2)
  float32 (corrected/dark-subtracted burst)                    -> float32 TIFF
The remap is the same code/maps as the GUI (stem_daq_gui.apply_column_map + sensor_column_map.json, default map "10c"):
  * ZLP columns 0..767: the 4 read passes are averaged into 192 columns  (--zlp-average mean, default; float32 result)
    or --zlp-average none: keep the first pass only, so integers stay integers (int16 stays int16)
  * CORE lanes re-ordered, "V" row flips on some column groups -> remapped image is 1024 x 3264
Output is an uncompressed classic TIFF written by this script (no extra packages besides numpy + h5py).

usage:
  python burst_to_tiff.py burst.h5                       # all frames, multi-page TIFF  -> burst.tif
  python burst_to_tiff.py burst.h5 --what sum            # one image: sum over frames (int32 / float32)
  python burst_to_tiff.py burst.h5 --what mean           # one image: mean over frames (float32)
  python burst_to_tiff.py burst.h5 --frames 5:100        # only frames 5..99
  python burst_to_tiff.py burst.h5 --map none            # no remap, just the proper-typed TIFF (1024 x 3840)
  python burst_to_tiff.py burst.h5 -o out.tif --map-json path\\to\\sensor_column_map.json
NOTE: zero-filled (missing) tiles stay zero. Read the TIFF as the type it carries (int16 is signed; do not view as uint16)."""
import argparse
import json
import os
import struct
import sys

import numpy as np

try:
    import h5py
except ImportError:
    sys.exit("h5py is required")

H, W = 1024, 3840


# ----------------------------------------------------------------------------------------- column maps (as in the GUI)
def find_map_json(explicit):
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [explicit] if explicit else []
    cands += [os.path.join(here, "sensor_column_map.json")]
    p = here
    for _ in range(6):                       # search upwards for <repo>/cpp_daqiri/gui/sensor_column_map.json
        cands.append(os.path.join(p, "cpp_daqiri", "gui", "sensor_column_map.json"))
        p = os.path.dirname(p)
    for c in cands:
        if c and os.path.isfile(c):
            return c
    sys.exit("sensor_column_map.json not found; pass --map-json <path>")


def load_map(path, name):
    with open(path) as fh:
        data = json.load(fh)
    entry = data.get(name)
    if not isinstance(entry, dict) or "columns" not in entry:
        names = [k for k, v in data.items() if isinstance(v, dict) and "columns" in v]
        sys.exit(f"map {name!r} not in {path}; available: {names}")
    columns = np.array(entry["columns"], dtype=int)
    if columns.min() < 0 or columns.max() >= W:
        sys.exit("map columns out of range")
    ops = {k: np.array(v, dtype=int) for k, v in entry.get("row_ops", {}).items() if v}
    if entry.get("vflip_columns"):
        ops["V"] = np.array(entry["vflip_columns"], dtype=int)
    return {"columns": columns, "row_ops": ops, "zlp_sum_passes": bool(entry.get("zlp_sum_passes"))}


def apply_column_map(image, column_map, zlp_average):
    """Same operations/order as stem_daq_gui.apply_column_map; dtype-preserving except the optional ZLP mean."""
    if column_map.get("zlp_sum_passes") and zlp_average == "mean":
        image = image.astype(np.float32)
        image[:, :192] = image[:, :768].reshape(H, 4, 192).mean(axis=1)
    out = image[:, column_map["columns"]]
    for op, cols in column_map.get("row_ops", {}).items():
        if op == "V":
            out[:, cols] = out[::-1, cols]
        elif op == "S":
            out[:, cols] = np.roll(out[:, cols], 512, axis=0)
        elif op == "M":
            out[:, cols] = np.concatenate([out[:512][::-1][:, cols], out[512:][::-1][:, cols]])
        elif op == "X":
            top, bottom = out[32:512][:, cols], out[512:992][:, cols]
            out[32:512, cols], out[512:992, cols] = bottom, top
        elif op == "I":
            out[32:512, cols] = out[32:512][::-1][:, cols]
            out[512:992, cols] = out[512:992][::-1][:, cols]
    return out


# ----------------------------------------------------------------------------------------- minimal TIFF writer
_FMT = {np.dtype("<i2"): (16, 2), np.dtype("<u2"): (16, 1), np.dtype("<i4"): (32, 2), np.dtype("<f4"): (32, 3)}


class TiffWriter:
    """Uncompressed little-endian classic TIFF, one strip per page, multi-page, signed/float aware."""

    def __init__(self, path, description=""):
        self.f = open(path, "wb")
        self.f.write(b"II*\x00" + struct.pack("<I", 0))
        self.link_pos = 4                     # where the pointer to the next IFD must be written
        self.description = description.encode("ascii", "replace") + b"\x00" if description else b""
        self.pages = 0

    def add(self, img):
        img = np.ascontiguousarray(img)
        dt = img.dtype.newbyteorder("<")
        img = img.astype(dt, copy=False)
        if dt not in _FMT:
            raise ValueError(f"unsupported dtype {dt}")
        bits, fmt = _FMT[dt]
        h, w = img.shape
        f = self.f
        data_off = f.tell()
        f.write(img.tobytes())
        nbytes = img.nbytes
        if f.tell() % 2:
            f.write(b"\x00")
        desc_off = 0
        if self.description and self.pages == 0:
            desc_off = f.tell()
            f.write(self.description)
            if f.tell() % 2:
                f.write(b"\x00")
        ifd_off = f.tell()
        entries = [
            (256, 4, 1, w), (257, 4, 1, h), (258, 3, 1, bits), (259, 3, 1, 1), (262, 3, 1, 1),
        ]
        if desc_off:
            entries.append((270, 2, len(self.description), desc_off))
        entries += [
            (273, 4, 1, data_off), (277, 3, 1, 1), (278, 4, 1, h), (279, 4, 1, nbytes),
            (284, 3, 1, 1), (339, 3, 1, fmt),
        ]
        entries.sort()
        f.write(struct.pack("<H", len(entries)))
        for tag, typ, count, val in entries:
            f.write(struct.pack("<HHI", tag, typ, count) + (struct.pack("<HH", val, 0) if typ == 3 else struct.pack("<I", val)))
        next_pos = f.tell()
        f.write(struct.pack("<I", 0))
        end = f.tell()
        f.seek(self.link_pos)
        f.write(struct.pack("<I", ifd_off))
        f.seek(end)
        self.link_pos = next_pos
        self.pages += 1
        if end > 4_000_000_000:
            raise RuntimeError("classic TIFF would exceed 4 GB; use --frames to write fewer frames or --what sum/mean")

    def close(self):
        self.f.close()


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("burst")
    ap.add_argument("-o", "--output")
    ap.add_argument("--what", choices=["frames", "sum", "mean"], default="frames")
    ap.add_argument("--frames", default="", help="slice start:stop of frame indices, e.g. 0:128 (default all)")
    ap.add_argument("--map", default="10c", help="map name in sensor_column_map.json (default 10c = GUI default for build10c) or 'none'")
    ap.add_argument("--map-json")
    ap.add_argument("--zlp-average", choices=["mean", "none"], default="mean")
    a = ap.parse_args()

    out_path = a.output or os.path.splitext(a.burst)[0] + (".tif" if a.what == "frames" else f"_{a.what}.tif")
    cmap = None
    mpath = None
    if a.map.lower() != "none":
        mpath = find_map_json(a.map_json)
        cmap = load_map(mpath, a.map)

    with h5py.File(a.burst, "r") as fh:
        key = "frames" if "frames" in fh else next(iter(fh.keys()))
        ds = fh[key]
        if ds.ndim != 3 or ds.shape[1:] != (H, W):
            sys.exit(f"unexpected dataset shape {ds.shape}")
        attrs = {k: (v.decode() if isinstance(v, bytes) else (v.item() if hasattr(v, "item") else v)) for k, v in ds.attrs.items()}
        start, stop = 0, ds.shape[0]
        if a.frames:
            s, _, e = a.frames.partition(":")
            start, stop = int(s or 0), int(e or ds.shape[0])
        stop = min(stop, ds.shape[0])
        src_dtype = ds.dtype
        is_float = src_dtype.kind == "f"
        if src_dtype.kind == "u":
            print("WARNING: dataset is unsigned; writing unsigned. (Receiver raw bursts are int16.)")
        # output dtype
        zlp_mean = bool(cmap and cmap["zlp_sum_passes"] and a.zlp_average == "mean")
        if a.what == "mean" or is_float or zlp_mean:
            out_dtype = np.dtype("<f4")
        elif a.what == "sum":
            out_dtype = np.dtype("<i4")
        else:
            out_dtype = np.dtype("<i2") if src_dtype.kind == "i" else np.dtype("<u2")
        desc = json.dumps({
            "source": os.path.basename(a.burst), "source_dtype": str(src_dtype), "what": a.what, "frames": [start, stop],
            "map": a.map, "map_json": os.path.basename(mpath) if mpath else None, "zlp_average": a.zlp_average if cmap else None,
            "output_dtype": str(out_dtype), "source_attrs": attrs,
        }, default=str)
        print(f"{a.burst}: {ds.shape} {src_dtype}; frames {start}:{stop}; map={a.map}; zlp_average={a.zlp_average}; "
              f"-> {out_dtype} {a.what} {out_path}")
        wr = TiffWriter(out_path, desc)
        acc = None
        n = 0
        for i in range(start, stop):
            fr = ds[i]
            img = apply_column_map(fr, cmap, a.zlp_average) if cmap else fr
            if a.what == "frames":
                wr.add(img.astype(out_dtype, copy=False) if img.dtype != out_dtype else img)
            else:
                acc = img.astype(np.float64 if out_dtype.kind == "f" else np.int64) if acc is None else acc + img
            n += 1
        if a.what == "sum":
            wr.add(acc.astype(out_dtype))
        elif a.what == "mean":
            wr.add((acc / max(n, 1)).astype(out_dtype))
        wr.close()
    print(f"wrote {wr.pages} page(s), image {img.shape[0]} x {img.shape[1]}, type {out_dtype}")


if __name__ == "__main__":
    main()
