#!/usr/bin/env python3
"""Build a timestamped, archived dark frame from the raw bursts of a GUI "Take dark" capture.

Run on the receiver host (igx-daq2) from the repository root:
  python3 -m scripts.dark.take_dark_from_bursts --bursts '/home/.../darks/raw/dark_<stamp>_rx*_raw.h5' \
      --archive-dir ~/jrenner/stem_daqiri_run/bursts/darks --container-dir /data/darks --stamp <stamp>

Frames: until the FPGA and receiver share tile masks, a frame counts as complete when it holds every piece that
is available, i.e. its non-zero pixel fraction equals the best frame's (within --coverage-tolerance). The burst
with the most complete frames is averaged (mean, temporal stddev, blinker repair as in make_dark_frame); the
other burst, if any, is used as an independent check (residual after subtraction).

Row orientation: native FPGA bursts are already placed by RX (top imaging and bottom reference rows reversed)
and tagged flip_top_imaging_rows / flip_bottom_reference_rows. The tags are copied to every output dataset, as in
make_dark_frame; the frames are never flipped again. All bursts must carry the same tags.

Output: <archive-dir>/dark_<stamp>.h5 (same datasets as make_dark_frame: /processed, /raw_dark_mean,
/dark_stddev, /blinker_mask, /valid_pixel_mask, plus provenance attributes), one line appended to
<archive-dir>/index.jsonl, and a JSON summary on the last stdout line for the GUI.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import sys
import time
from pathlib import Path

from scripts.dark.make_dark_frame import repair_blinker_pixels, write_dark_frame


def frame_coverage(dataset, chunk: int = 16):
    import numpy as np

    cov = np.empty(dataset.shape[0], dtype=np.float64)
    for i in range(0, dataset.shape[0], chunk):
        block = dataset[i:i + chunk]
        cov[i:i + len(block)] = (block != 0).mean(axis=(1, 2))
    return cov


ROW_FLIP_KEYS = ("flip_top_imaging_rows", "flip_bottom_reference_rows")


def read_row_layout_version(dataset) -> int:
    """make_dark_frame rule: a missing detector_row_layout_version means version 1 (cd5d807 receivers)."""
    import numpy as np

    value = np.asarray(dataset.attrs.get("detector_row_layout_version", 1))
    if value.size != 1 or value.dtype.kind not in "iu" or value.item() not in (1, 2):
        raise ValueError(f"{dataset.file.filename}: unsupported detector_row_layout_version")
    return int(value.item())


def read_row_flips(dataset) -> tuple[bool, bool]:
    """Same rules as make_dark_frame: both tags or none (= unflipped), each a scalar 0 or 1."""
    import numpy as np

    present = [key in dataset.attrs for key in ROW_FLIP_KEYS]
    if any(present) and not all(present):
        raise ValueError(f"{dataset.file.filename}: needs both row-orientation attributes")
    flips = []
    for key in ROW_FLIP_KEYS:
        value = np.asarray(dataset.attrs.get(key, 0))
        if value.size != 1 or value.item() not in (0, 1):
            raise ValueError(f"{dataset.file.filename}: {key} must be a scalar 0 or 1")
        flips.append(bool(value.item()))
    return flips[0], flips[1]


def main() -> None:
    import h5py
    import numpy as np

    ap = argparse.ArgumentParser()
    ap.add_argument("--bursts", required=True, help="glob of the raw burst files (one per receiver)")
    ap.add_argument("--dataset", default="/frames")
    ap.add_argument("--archive-dir", type=Path, required=True)
    ap.add_argument("--container-dir", default="/data/darks", help="archive-dir as seen inside the RX container")
    ap.add_argument("--stamp", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--note", default="")
    ap.add_argument("--min-frames", type=int, default=32)
    ap.add_argument("--coverage-tolerance", type=float, default=0.002)
    ap.add_argument("--blinker-std-threshold", type=float, default=500.0)
    ap.add_argument("--repair-neighbors", type=int, default=10)
    ap.add_argument("--edge-rows", type=int, default=32)
    ap.add_argument("--delete-bursts", action="store_true", help="remove the raw bursts after a successful dark")
    ap.add_argument("--context", default="", help="JSON object from the GUI (tile ids, master-only, processor flags ...) stored in the dark's metadata")
    o = ap.parse_args()

    def fail(msg: str) -> None:
        print(json.dumps({"ok": False, "error": msg}))
        sys.exit(1)

    paths = sorted(glob.glob(os.path.expanduser(o.bursts)))
    if not paths:
        fail(f"no burst files match {o.bursts}")

    bursts = []
    for p in paths:
        with h5py.File(p, "r") as f:
            ds = f[o.dataset]
            try:
                row_flips = read_row_flips(ds)
                layout = read_row_layout_version(ds)
            except ValueError as error:
                fail(str(error))
            def attr_json(name):
                value = ds.attrs.get(name)
                if isinstance(value, bytes):
                    value = value.decode(errors="replace")
                try:
                    return json.loads(value) if value else None
                except (TypeError, ValueError):
                    return None
            stage_attr = ds.attrs.get("processing_stage")
            burst_meta = {"burst_stage": stage_attr.decode() if isinstance(stage_attr, bytes) else stage_attr,
                          "bad_pixel_filter": attr_json("bad_pixel_filter"), "sensor_remap": attr_json("sensor_remap")}
            cov = frame_coverage(ds)
            best = float(cov.max())
            sel = np.flatnonzero(cov >= best - o.coverage_tolerance) if best > 0 else np.array([], dtype=int)
            bursts.append({"path": p, "coverage": best, "frames": sel, "n": int(ds.shape[0]),
                           "first_frame": int(ds.attrs.get("first_frame", -1)),
                           "receiver_id": int(ds.attrs.get("receiver_id", -1)), "row_flips": row_flips,
                           "layout": layout, "meta": burst_meta})
    if len({(b["row_flips"], b["layout"]) for b in bursts}) > 1:
        fail("bursts disagree on row orientation: " + ", ".join(
            f"{os.path.basename(b['path'])} {b['row_flips']} v{b['layout']}" for b in bursts))
    src = max(bursts, key=lambda b: len(b["frames"]))
    if len(src["frames"]) < o.min_frames:
        fail("not enough complete frames: " + ", ".join(
            f"{os.path.basename(b['path'])} {len(b['frames'])}/{b['n']} at coverage {b['coverage']:.3f}" for b in bursts))

    with h5py.File(src["path"], "r") as f:
        ds = f[o.dataset]
        shape = ds.shape
        acc = np.zeros(shape[1:], dtype=np.float64)
        acc2 = np.zeros(shape[1:], dtype=np.float64)
        for i in src["frames"]:
            x = ds[int(i)].astype(np.float64)
            acc += x
            acc2 += x * x
    n = len(src["frames"])
    mean = acc / n
    std = np.sqrt(np.maximum(acc2 / n - mean * mean, 0.0))
    mean = mean.astype(np.float32)
    std = std.astype(np.float32)
    dark, blinkers, repaired, unrepaired = repair_blinker_pixels(
        mean, std, o.blinker_std_threshold, o.repair_neighbors, o.edge_rows)
    valid = ~blinkers

    present = (mean != 0) & valid
    qc = {"noise_median": float(np.median(std[present])) if present.any() else None,
          "noise_p99": float(np.percentile(std[present], 99)) if present.any() else None}
    others = [b for b in bursts if b is not src and len(b["frames"]) > 0]
    if others:
        chk = others[0]
        with h5py.File(chk["path"], "r") as f:
            ds = f[o.dataset]
            idx = chk["frames"][:: max(1, len(chk["frames"]) // 16)][:16]
            res = np.stack([ds[int(i)].astype(np.float32) for i in idx]) - dark
        r = res[:, present]
        med = float(np.median(r))
        qc.update({"check_burst": os.path.basename(chk["path"]), "check_frames": int(len(idx)),
                   "residual_median": med,
                   "residual_noise": float(np.median(np.abs(r - med)) * 1.4826),
                   "residual_mean_p1": float(np.percentile(res.mean(0)[present], 1)),
                   "residual_mean_p99": float(np.percentile(res.mean(0)[present], 99))})

    out = o.archive_dir.expanduser() / f"dark_{o.stamp}.h5"
    write_dark_frame(out, "/processed", dark, mean, std, blinkers, valid, n, Path(src["path"]), o.dataset,
                     int(src["frames"][0]), shape, o.blinker_std_threshold, o.repair_neighbors, o.edge_rows,
                     repaired, unrepaired, "/dark_stddev", "/blinker_mask", "/valid_pixel_mask", "/raw_dark_mean",
                     "gzip", row_flips=src["row_flips"], row_layout_version=src["layout"])
    try:
        context = json.loads(o.context) if o.context else {}
    except ValueError:
        context = {}
    dark_meta = {**src["meta"], "context": context, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    summary = {
        "dark_meta": dark_meta,
        "ok": True, "stamp": o.stamp, "host": socket.gethostname(), "host_path": str(out),
        "container_path": f"{o.container_dir.rstrip('/')}/{out.name}", "note": o.note,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_burst": os.path.basename(src["path"]), "receiver_id": src["receiver_id"],
        "first_frame": src["first_frame"], "frames_used": n, "frames_in_burst": src["n"],
        "frame_indices_skipped": [int(i) for i in sorted(set(range(src["n"])) - set(src["frames"].tolist()))][:32],
        "coverage": src["coverage"], "blinker_pixels": int(blinkers.sum()),
        "flip_top_imaging_rows": int(src["row_flips"][0]), "flip_bottom_reference_rows": int(src["row_flips"][1]),
        "detector_row_layout_version": src["layout"], **qc,
        "bursts": [{"file": os.path.basename(b["path"]), "complete_frames": len(b["frames"]), "frames": b["n"],
                    "coverage": b["coverage"], "first_frame": b["first_frame"]} for b in bursts],
    }
    with h5py.File(out, "a") as f:
        for k, v in summary.items():
            if k not in ("bursts", "frame_indices_skipped", "dark_meta") and v is not None:
                f["/processed"].attrs[f"take_dark_{k}"] = v
        f["/processed"].attrs["dark_meta_json"] = json.dumps(dark_meta)
        f["/processed"].attrs["take_dark_summary_json"] = json.dumps(summary)
    with open(o.archive_dir.expanduser() / "index.jsonl", "a") as f:
        f.write(json.dumps(summary) + "\n")
    if o.delete_bursts:
        for b in bursts:
            os.remove(b["path"])
        summary["raw_bursts_deleted"] = True
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
