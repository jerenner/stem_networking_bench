#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build the receiver's sensor-remap tables from gui/sensor_column_map.json.

The receiver applies the remap in the tile gather (common/stem_sensor_remap.h):
  col[native_column]   -> sensor column (permutation of 0..3839)
  vflip[sensor_column] -> column is flipped vertically (row 1023 - r)
Output layout: ZLP = 4 read passes side by side (columns 0..767), each pass
permuted like the GUI's 192-column ZLP block; core = columns 768..3839.
GUI maps with `zlp_sum_passes` average the passes for display only; the
receiver keeps all four passes (the GUI sums them for display).

Usage: make_receiver_remap.py [-o configs/sensor_remaps.json] [names...]
Default names: 10c-site1-H5 (installation site) and 10c (LBNL).
"""
import argparse
import json
import os

import numpy as np

WIDTH = 3840
ZLP_PASS = 192
ZLP_COLUMNS = 4 * ZLP_PASS
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MAP_FILE = os.path.join(HERE, "..", "gui", "sensor_column_map.json")


def fnv1a64(col, vflip):
    h = 1469598103934665603
    data = np.asarray(col, dtype="<u2").tobytes() + np.asarray(vflip, dtype=np.uint8).tobytes()
    for byte in data:
        h ^= byte
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def build_remap(entry):
    """entry: a sensor_column_map.json map (3264 display columns). Returns (col, vflip)."""
    display = np.array(entry["columns"], dtype=int)  # display column -> native column
    if len(display) != WIDTH - ZLP_COLUMNS + ZLP_PASS:
        raise ValueError(f"expected 3264 display columns, got {len(display)}")
    ops = {k: v for k, v in entry.get("row_ops", {}).items() if v}
    if entry.get("vflip_columns"):
        ops["V"] = entry["vflip_columns"]
    if set(ops) - {"V"}:
        raise ValueError(f"unsupported row ops {sorted(set(ops) - {'V'})}; only V is implemented")
    v_display = set(int(c) for c in ops.get("V", []))
    if not entry.get("zlp_sum_passes"):
        raise ValueError("map without zlp_sum_passes is not supported (ZLP layout unknown)")
    if display[:ZLP_PASS].max() >= ZLP_PASS or display[:ZLP_PASS].min() < 0:
        raise ValueError("ZLP display columns must come from native pass 0 (columns 0..191)")
    col = np.full(WIDTH, -1, dtype=int)
    vflip = np.zeros(WIDTH, dtype=np.uint8)
    for d in range(ZLP_PASS):
        for p in range(4):
            col[p * ZLP_PASS + display[d]] = p * ZLP_PASS + d
            vflip[p * ZLP_PASS + d] = d in v_display
    for d in range(ZLP_PASS, len(display)):
        dest = ZLP_COLUMNS + d - ZLP_PASS
        col[display[d]] = dest
        vflip[dest] = d in v_display
    if sorted(col.tolist()) != list(range(WIDTH)):
        raise ValueError("generated column table is not a permutation")
    return col.astype(np.uint16), vflip


def apply_remap(native_frame, col, vflip):
    """NumPy reference of the gather placement: native (oriented) 1024x3840 -> sensor order."""
    out = np.empty_like(native_frame)
    out[:, col] = native_frame  # native column c -> sensor column col[c]
    flipped = np.flatnonzero(vflip)
    out[:, flipped] = out[::-1, flipped]
    return out


def build_file(names, map_file=DEFAULT_MAP_FILE):
    with open(map_file) as handle:
        data = json.load(handle)
    maps = {}
    for name in names:
        col, vflip = build_remap(data[name])
        maps[name] = {
            "description": f"{name} from sensor_column_map.json ({data[name].get('base', 'no base')}); "
                           "ZLP passes side by side, V = vertical flip of the listed sensor columns",
            "hash": f"{fnv1a64(col, vflip):016x}",
            "col": [int(c) for c in col],
            "vflip": [int(c) for c in np.flatnonzero(vflip)],
        }
    return {"format": 1, "width": WIDTH, "maps": maps}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", default=["10c-site1-H5", "10c"])
    parser.add_argument("-o", "--output", default=os.path.join(HERE, "..", "configs", "sensor_remaps.json"))
    parser.add_argument("--map-file", default=DEFAULT_MAP_FILE)
    args = parser.parse_args()
    doc = build_file(args.names, args.map_file)
    with open(args.output, "w") as handle:
        json.dump(doc, handle, separators=(",", ":"))
        handle.write("\n")
    for name, entry in doc["maps"].items():
        print(f"{name}: hash {entry['hash']}, {len(entry['vflip'])} flipped columns")
    print("wrote", os.path.normpath(args.output))


if __name__ == "__main__":
    main()
