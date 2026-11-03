"""Display column maps for the DM viewer (numpy only; no Qt).

Port of the Qt GUI's apply_column_map: the receiver delivers 1024 x 3840 frames in receiver column order, the display wants
the physical sensor order. The map data is the SAME sensor_column_map.json the Qt GUI reads (single source of truth).
"""

import json
import os

import numpy as np

DEFAULT_MAP = "10c"
FRAME_SHAPE = (1024, 3840)


def default_map_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for candidate in (os.path.join(here, "sensor_column_map.json"),
                      os.path.join(here, "..", "gui", "sensor_column_map.json")):
        if os.path.exists(candidate):
            return candidate
    return None


def load_column_maps(path=None):
    """name -> {"columns", "row_ops", "zlp_sum_passes"} for the maps the GUI offers; {} if the file is unusable."""
    path = path or default_map_path()
    try:
        with open(path) as handle:
            data = json.load(handle)
        h1 = np.array(data["H1"])
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    if sorted(h1.tolist()) != list(range(FRAME_SHAPE[1])):
        return {}
    maps = {"H1": {"columns": h1}}
    for name, entry in data.items():
        if isinstance(entry, dict) and "columns" in entry:
            columns = np.array(entry["columns"], dtype=int)
            if columns.min() < 0 or columns.max() >= FRAME_SHAPE[1]:
                continue
            ops = {k: np.array(v, dtype=int) for k, v in entry.get("row_ops", {}).items() if v}
            if entry.get("vflip_columns"):
                ops["V"] = np.array(entry["vflip_columns"], dtype=int)
            maps[name] = {"columns": columns, "row_ops": ops, "zlp_sum_passes": bool(entry.get("zlp_sum_passes"))}
    for name in data.get("hidden_in_gui", []):
        maps.pop(name, None)
    return maps


def apply_column_map(image, column_map):
    """Same arithmetic as the GUI's apply_column_map. Other shapes are returned unchanged."""
    if image.ndim != 2 or image.shape != FRAME_SHAPE:
        return image
    if column_map.get("zlp_sum_passes"):
        image = image.copy()
        image[:, :192] = image[:, :768].reshape(1024, 4, 192).mean(axis=1)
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


def select_map(name, maps=None):
    """Column map by name; None for "off"/"" (show the receiver order) and for an unknown name."""
    if not name or str(name).lower() == "off":
        return None
    maps = load_column_maps() if maps is None else maps
    return maps.get(name)
