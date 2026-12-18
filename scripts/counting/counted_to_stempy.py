#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turn counted event files of stem_daqiri_rx (schema stem.counted.v1) into one stempy file.

Pass the files of all receivers and hosts that recorded the same scan: frames are placed by their
detector frame number, so the order of the files does not matter.

    python counted_to_stempy.py host0.h5 host1.h5 --scan-shape 512 512 -o scan.h5

Scan position = (frame number - first frame) // frames per position. The first frame is the lowest
one found unless --first-frame is given. Frames no file contains stay empty and are reported.
Read the result with stempy.io.load_electron_counts("scan.h5").
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

BLOCK = 16384  # frames converted at a time
SAME_IN_ALL_FILES = ("method", "low_threshold", "high_threshold", "frame_height", "frame_width",
                     "excluded_edge_rows", "zlp_width", "zlp_low_threshold", "zlp_high_threshold")


def check_compatible(files):
    first = files[0]["counted"].attrs
    for f in files:
        attrs = f["counted"].attrs
        if attrs["schema"] != "stem.counted.v1":
            raise ValueError(f"{f.filename}: unknown schema {attrs['schema']!r}")
        if "frames" not in attrs:
            raise ValueError(f"{f.filename}: the recording was not finished")
        for key in SAME_IN_ALL_FILES:
            if attrs.get(key) != first.get(key):
                raise ValueError(f"{f.filename}: {key} differs from {files[0].filename}")
    return first


def write_stempy_metadata(out, attrs, sources):
    group = out.create_group("metadata/electron_counting")
    group.attrs["threshold_calculated"] = False
    group.attrs["background_threshold"] = float(attrs["low_threshold"])
    high = float(attrs["high_threshold"])
    group.attrs["x_ray_threshold"] = high if high > 0 else np.finfo(float).max
    for name in ("number_of_samples", "number_of_bins"):
        group.attrs[name] = 0
    for name in ("min_sample", "max_sample", "mean", "variance", "std_dev", "x_ray_threshold_n_sigma",
                 "background_threshold_n_sigma", "optimized_mean", "optimized_std_dev"):
        group.attrs[name] = 0.0
    extra = out.create_group("metadata/stem_daqiri")
    for key, value in attrs.items():
        extra.attrs[key] = value
    extra.attrs["source_files"] = ", ".join(str(s) for s in sources)
    return extra


def convert(sources, output, scan_shape, first_frame=None, frames_per_position=1):
    """Returns the number of scan frames that are in none of the files."""
    files = [h5py.File(s, "r") for s in sources]
    try:
        attrs = check_compatible(files)
        numbers = [f["counted/frame_number"][:].astype(np.int64) for f in files]
        if not sum(map(len, numbers)):
            raise ValueError("the files contain no frames")
        if first_frame is None:
            first_frame = min(int(n.min()) for n in numbers if len(n))
        positions = int(scan_shape[0]) * int(scan_shape[1])
        total = positions * frames_per_position
        seen = np.zeros(total, dtype=bool)
        vlen = h5py.vlen_dtype(np.uint32)
        with h5py.File(output, "w-") as out:
            out.attrs["version"] = 3
            group = out.create_group("electron_events")
            scan = group.create_dataset("scan_positions", data=np.arange(positions, dtype=np.int64))
            scan.attrs["Nx"], scan.attrs["Ny"] = int(scan_shape[1]), int(scan_shape[0])
            frames = group.create_dataset("frames", (total,), dtype=vlen)
            frames.attrs["Nx"] = int(attrs["frame_height"])   # stempy: first axis of the frame
            frames.attrs["Ny"] = int(attrs["frame_width"])
            for f, number in zip(files, numbers):
                counted = f["counted"]
                start, count = counted["event_start"][:], counted["event_count"][:]
                target = number - first_frame
                wanted = (target >= 0) & (target < total)
                if seen[target[wanted]].any() or len(np.unique(target)) != len(target):
                    raise ValueError(f"{f.filename}: contains frames that were already read")
                seen[target[wanted]] = True
                for begin in range(0, len(number), BLOCK):
                    part = slice(begin, begin + BLOCK)
                    if not wanted[part].any():
                        continue
                    base = int(start[part][0])
                    end = int(start[part][-1]) + int(count[part][-1])
                    events = counted["events"][base:end]
                    # Runs of consecutive frames are written in one go.
                    index = np.flatnonzero(wanted[part]) + begin
                    for run in np.split(index, np.flatnonzero(np.diff(target[index]) != 1) + 1):
                        lists = np.empty(len(run), dtype=vlen)
                        for k, i in enumerate(run):
                            lists[k] = events[int(start[i]) - base:int(start[i]) - base + int(count[i])]
                        frames[int(target[run[0]]):int(target[run[-1]]) + 1] = lists
            extra = write_stempy_metadata(out, attrs, sources)
            missing = int(total - seen.sum())
            extra.attrs["scan_frames_missing"] = missing
            extra.attrs["scan_rows"], extra.attrs["scan_columns"] = int(scan_shape[0]), int(scan_shape[1])
            extra.attrs["frames_per_position"] = int(frames_per_position)
            extra.attrs["first_frame"] = int(first_frame)
            for key in ("frames", "events", "buckets_dropped", "frames_overflowed", "incomplete_buckets"):
                extra.attrs[key] = sum(int(f["counted"].attrs[key]) for f in files)
        return missing
    finally:
        for f in files:
            f.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--scan-shape", nargs=2, type=int, required=True, metavar=("ROWS", "COLUMNS"))
    parser.add_argument("--first-frame", type=int, help="detector frame number of the first scan position")
    parser.add_argument("--frames-per-position", type=int, default=1)
    args = parser.parse_args()
    missing = convert(args.files, args.output, args.scan_shape, args.first_frame, args.frames_per_position)
    total = args.scan_shape[0] * args.scan_shape[1] * args.frames_per_position
    print(f"{args.output}: {total - missing} of {total} scan frames" + (f", {missing} missing (left empty)" if missing else ""))


if __name__ == "__main__":
    main()
