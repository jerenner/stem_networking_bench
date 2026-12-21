#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Turn counted event files of stem_daqiri_rx (schema stem.counted.v1) into one stempy file.

Pass the files of all receivers and hosts that recorded the same scan: frames are placed by their
detector frame number, so the order of the files does not matter.

    python counted_to_stempy.py host0.h5 host1.h5 --scan-shape 512 512 -o scan.h5

Scan position = (frame number - first frame) // frames per position. The first frame is the lowest
one found unless --first-frame is given. Frames no file contains stay empty and are reported.
Read the result with stempy.io.load_electron_counts("scan.h5").

Files recorded with `cluster: true` can be reduced to one hit per cluster or to pristine electrons:

    ... --select pristine --max-size 6 --max-length 0.75

Files recorded with `centroid: true` can be written on a finer pixel grid, for example 2048 x 1920
instead of 1024 x 960 with --upsample 2. A centre of gravity is pulled towards the pixel centre, which
would print the pixel grid into the image; so the offsets are first stretched to an even distribution
over the pixel (--raw-centroid leaves this out).
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

BLOCK = 16384  # frames converted at a time
SAME_IN_ALL_FILES = ("method", "low_threshold", "high_threshold", "frame_height", "frame_width",
                     "excluded_edge_rows", "zlp_width", "zlp_low_threshold", "zlp_high_threshold",
                     "select", "cluster_low_threshold", "pristine_max_size", "pristine_max_length")
SELECTIONS = ("all", "clusters", "pristine")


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


def keep_hits(cluster, length_unit, select, max_size=6, max_length=0.75):
    """The receiver's `select` rule for hits read from /counted/cluster."""
    keep = (cluster["flags"] & 1) != 0
    if select == "pristine":
        keep &= (cluster["hits"] == 1) & (cluster["size"] <= max_size)
        keep &= cluster["length"] * length_unit <= max_length + 1e-6
    return keep if select != "all" else np.ones(len(cluster), bool)


class FinerGrid:
    """Turns pixel + centroid offset into a pixel of a grid that is `factor` times finer."""

    def __init__(self, files, factor, even_out=True):
        self.factor, self.even_out = factor, even_out
        self.height, self.width = (int(files[0]["counted"].attrs[k]) for k in ("frame_height", "frame_width"))
        self.unit = float(files[0]["counted/centroid"].attrs["unit_pixels"])
        self.random = np.random.default_rng(0)
        counts = np.zeros((2, 256))
        for f in files:
            data = f["counted/centroid"]
            for begin in range(0, len(data), 1 << 24):
                block = data[begin:begin + (1 << 24)].astype(np.int64) + 128
                for axis in (0, 1):
                    counts[axis] += np.bincount(block[:, axis], minlength=256)
        self.share = counts / max(counts[0].sum(), 1)
        self.below = np.cumsum(self.share, axis=1) - self.share

    def __call__(self, events, centroid):
        # The random part is within the resolution of the stored offset. It splits hits that lie
        # exactly between two fine pixels (offset 0 with an even factor) evenly.
        dither = self.random.random(centroid.shape)
        if self.even_out:
            index = centroid.astype(np.int64) + 128
            offset = np.stack([self.below[a][index[:, a]] + dither[:, a] * self.share[a][index[:, a]]
                               for a in (0, 1)], axis=1) - 0.5
        else:
            offset = (centroid + dither - 0.5) * self.unit
        position = np.stack([events // self.width, events % self.width], axis=1) + 0.5 + offset
        fine = np.floor(position * self.factor).astype(np.int64)
        fine = np.clip(fine, 0, np.array([self.height, self.width]) * self.factor - 1)
        return (fine[:, 0] * self.width * self.factor + fine[:, 1]).astype(np.uint32)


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


def convert(sources, output, scan_shape, first_frame=None, frames_per_position=1, select="all",
            max_size=6, max_length=0.75, upsample=1, even_out=True):
    """Returns the number of scan frames that are in none of the files."""
    files = [h5py.File(s, "r") for s in sources]
    try:
        attrs = check_compatible(files)
        for wanted, name in ((select != "all", "cluster"), (upsample > 1, "centroid")):
            if wanted and not all(name in f["counted"] for f in files):
                raise ValueError(f"this needs files recorded with `counting: {name}: true`")
        finer = FinerGrid(files, upsample, even_out) if upsample > 1 else None
        written = 0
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
            frames.attrs["Nx"] = int(attrs["frame_height"]) * upsample   # stempy: first axis of the frame
            frames.attrs["Ny"] = int(attrs["frame_width"]) * upsample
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
                    if finer:
                        events = finer(events, counted["centroid"][base:end])
                    keep = None
                    if select != "all":
                        cluster = counted["cluster"]
                        keep = keep_hits(cluster[base:end], cluster.attrs["length_unit_pixels"], select,
                                         max_size, max_length)
                    # Runs of consecutive frames are written in one go.
                    index = np.flatnonzero(wanted[part]) + begin
                    for run in np.split(index, np.flatnonzero(np.diff(target[index]) != 1) + 1):
                        lists = np.empty(len(run), dtype=vlen)
                        for k, i in enumerate(run):
                            hits = slice(int(start[i]) - base, int(start[i]) - base + int(count[i]))
                            lists[k] = events[hits] if keep is None else events[hits][keep[hits]]
                            if finer:
                                lists[k] = np.sort(lists[k])
                            written += len(lists[k])
                        frames[int(target[run[0]]):int(target[run[-1]]) + 1] = lists
            extra = write_stempy_metadata(out, attrs, sources)
            missing = int(total - seen.sum())
            extra.attrs["scan_frames_missing"] = missing
            extra.attrs["scan_rows"], extra.attrs["scan_columns"] = int(scan_shape[0]), int(scan_shape[1])
            extra.attrs["frames_per_position"] = int(frames_per_position)
            extra.attrs["first_frame"] = int(first_frame)
            if select != "all":
                extra.attrs["select"] = select
                if select == "pristine":
                    extra.attrs["pristine_max_size"] = int(max_size)
                    extra.attrs["pristine_max_length"] = float(max_length)
            if upsample > 1:
                extra.attrs["upsample"] = int(upsample)
                extra.attrs["centroid_evened_out"] = bool(even_out)
            extra.attrs["events_written"] = written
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
    parser.add_argument("--select", choices=SELECTIONS, default="all", help="needs cluster: true in the recording")
    parser.add_argument("--max-size", type=int, default=6, help="pristine: most pixels in the cluster")
    parser.add_argument("--max-length", type=float, default=0.75, help="pristine: largest rms length in pixels")
    parser.add_argument("--upsample", type=int, default=1, help="finer pixel grid from the centroids; needs centroid: true")
    parser.add_argument("--raw-centroid", action="store_true", help="with --upsample: use the offsets as recorded")
    args = parser.parse_args()
    if args.upsample < 1:
        parser.error("--upsample must be 1 or more")
    missing = convert(args.files, args.output, args.scan_shape, args.first_frame, args.frames_per_position,
                      args.select, args.max_size, args.max_length, args.upsample, not args.raw_centroid)
    total = args.scan_shape[0] * args.scan_shape[1] * args.frames_per_position
    print(f"{args.output}: {total - missing} of {total} scan frames" + (f", {missing} missing (left empty)" if missing else ""))


if __name__ == "__main__":
    main()
