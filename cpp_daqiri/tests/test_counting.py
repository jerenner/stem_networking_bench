#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Electron counting and the counted HDF5 files, on the CPU (see cuda_on_cpu.py).

Feeds frames through the real CUDA kernels and the real file writer and compares the files with
  * a NumPy version of stempy's local-maximum rule, for every option;
  * stempy itself, if it is installed: the same events, and the same objects, types and attributes in
    the HDF5 file as SparseArray.write_to_hdf5.

Needs a C++17 compiler, the HDF5 C library, numpy and h5py.
    HDF5_ROOT=/opt/homebrew CXX=c++ python test_counting.py
"""

import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import warnings

import h5py
import numpy as np

import cuda_on_cpu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "scripts" / "counting"))
import counted_to_stempy  # noqa: E402
import counting_thresholds  # noqa: E402

HARNESS = r'''
#include <chrono>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "stem_counted_output.h"
namespace stem {
std::string sensor_remap_description() { return "{\"name\":\"test\"}"; }
std::string processing_state_description() { return "{}"; }
const char* processing_stage_name(ProcessingStage) { return "corrected"; }
}
// argv: frames.bin dtype H W frames_per_bucket receivers first_frame missing_bucket | key=value ...
int main(int argc, char** argv) {
  using namespace stem;
  const std::string dtype = argv[2];
  const uint32_t height = std::stoul(argv[3]), width = std::stoul(argv[4]);
  const uint32_t bucket = std::stoul(argv[5]), receivers = std::stoul(argv[6]);
  const uint64_t first = std::stoull(argv[7]);
  const long missing = std::stol(argv[8]);
  const SampleType type = dtype == "float32" ? SampleType::kFloat32
      : dtype == "int16" ? SampleType::kInt16 : SampleType::kUint16;
  CountedOutputConfig config;
  config.enabled = true;
  config.start_recording = true;
  config.capture_counter_file = "";
  uint32_t zlp_width = 0, sessions = 1;
  int then_patch = -1;  // patch size of the second recording, set at run time
  for (int i = 9; i < argc; ++i) {
    const std::string item = argv[i], key = item.substr(0, item.find('=')),
                      value = item.substr(item.find('=') + 1);
    auto& t = config.runtime.thresholds;
    if (key == "method") t.method = parse_counting_method(value);
    else if (key == "low") t.low = std::stod(value);
    else if (key == "high") t.high = std::stod(value);
    else if (key == "zlp_low") t.zlp_low = std::stod(value);
    else if (key == "zlp_high") t.zlp_high = std::stod(value);
    else if (key == "zlp_width") zlp_width = std::stoul(value);
    else if (key == "edge") t.excluded_edge_rows = std::stoul(value);
    else if (key == "select") t.select = parse_counting_selection(value);
    else if (key == "cluster_low") t.cluster_low = std::stod(value);
    else if (key == "max_size") t.pristine_max_size = std::stoul(value);
    else if (key == "max_length") t.pristine_max_length = std::stod(value);
    else if (key == "centroid") config.runtime.centroid = value == "1";
    else if (key == "cluster") config.runtime.cluster = value == "1";
    else if (key == "patch") config.runtime.patch = std::stoul(value);
    else if (key == "then_patch") then_patch = std::stoi(value);
    else if (key == "format") config.runtime.format = parse_counted_format(value);
    else if (key == "path") config.runtime.filepath_template = value;
    else if (key == "rows") config.runtime.scan_rows = std::stoul(value);
    else if (key == "columns") config.runtime.scan_columns = std::stoul(value);
    else if (key == "per_position") config.runtime.frames_per_position = std::stoul(value);
    else if (key == "max_frames") config.runtime.max_frames = std::stoull(value);
    else if (key == "max_events") config.max_events_per_frame = std::stoul(value);
    else if (key == "sessions") sessions = std::stoul(value);
    else throw std::runtime_error("unknown option " + key);
  }
  const size_t frame_bytes = size_t{height} * width * sample_type_bytes(type);
  CountedOutput output(config, height, width, bucket, receivers, zlp_width);
  for (uint32_t session = 0; session < sessions; ++session) {
    if (session > 0) {
      auto runtime = output.state().config;
      if (then_patch >= 0) { runtime.patch = then_patch; output.configure(runtime); }
      output.start();
    }
    FILE* in = std::fopen(argv[1], "rb");
    if (!in) { return 2; }
    std::vector<uint8_t> data(frame_bytes * bucket);
    for (uint64_t index = 0;; ++index) {
      const size_t frames = std::fread(data.data(), frame_bytes, bucket, in);
      if (frames == 0) { break; }
      if (static_cast<long>(index) == missing) { continue; }
      BatchMetadata metadata;
      metadata.receiver_id = static_cast<uint32_t>(index % receivers);
      metadata.first_frame = first + index * bucket;
      metadata.frames = static_cast<uint32_t>(frames);
      metadata.complete = index != 1;
      // This test must see every bucket: wait until a buffer is free.
      const uint64_t dropped = output.state().buckets_dropped;
      output.submit(data.data(), type, metadata, nullptr);
      while (output.state().buckets_dropped == dropped && output.state().recording &&
             output.state().frames + 2 * bucket < (index + 1) * bucket && missing < 0) {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    }
    std::fclose(in);
    output.drain();
    const auto state = output.state();
    if (!state.last_error.empty()) { std::cerr << state.last_error << "\n"; return 3; }
    std::printf("%s %llu %llu %llu %llu %llu\n", state.current_file.c_str(),
                (unsigned long long)state.frames, (unsigned long long)state.events,
                (unsigned long long)state.buckets_dropped, (unsigned long long)state.frames_overflowed,
                (unsigned long long)state.incomplete_buckets);
  }
}
'''


def build(folder: Path) -> Path:
    cuda_on_cpu.write_shims(folder)
    (folder / "stem_counting.cpp").write_text(
        cuda_on_cpu.to_cpp((ROOT / "common" / "stem_counting.cu").read_text()))
    (folder / "harness.cpp").write_text(HARNESS)
    root = os.environ.get("HDF5_ROOT", "")
    hdf5 = [f"-I{root}/include", f"-L{root}/lib", f"-Wl,-rpath,{root}/lib"] if root else \
        ["-I/usr/include/hdf5/serial", "-L/usr/lib/x86_64-linux-gnu/hdf5/serial",
         "-L/usr/lib/aarch64-linux-gnu/hdf5/serial"]
    command = shlex.split(os.environ.get("CXX", "c++")) + [
        "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2", "-fsanitize=address,undefined",
        "-DSTEM_DAQIRI_HAVE_HDF5=1", f"-I{folder}", f"-I{ROOT / 'common'}", f"-I{ROOT / 'rx'}", *hdf5,
        str(folder / "stem_counting.cpp"), str(folder / "harness.cpp"),
        str(ROOT / "rx" / "stem_counted_output.cpp"), "-lhdf5", "-lpthread", "-o", str(folder / "harness")]
    subprocess.run(command, check=True)
    return folder / "harness"


def reference(frames, low, high, method="local_max", edge=0, zlp_width=0, zlp_low=None, zlp_high=None):
    """stempy's rule in NumPy: list of ascending flat indices per frame."""
    lows = np.full(frames.shape[2], low, float)
    highs = np.full(frames.shape[2], high or np.inf, float)
    lows[:zlp_width] = low if zlp_low is None else zlp_low
    highs[:zlp_width] = (high or np.inf) if zlp_high is None else zlp_high
    out = []
    for frame in frames.astype(np.float64):
        kept = np.where((frame <= lows) | (frame >= highs), 0.0, frame)
        kept = kept[edge:frame.shape[0] - edge]
        hit = kept > 0
        if method == "local_max":
            padded = np.pad(kept, 1, constant_values=-1.0)
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr or dc:
                        hit &= kept > padded[1 + dr:1 + dr + kept.shape[0], 1 + dc:1 + dc + kept.shape[1]]
        rows, columns = np.nonzero(hit)
        out.append(((rows + edge) * frame.shape[1] + columns).astype(np.uint32))
    return out


def reference_shapes(frames, hits, low, high, cluster_low=None, edge=0, zlp_width=0, zlp_low=None, zlp_high=None):
    """Cluster and centroid of every hit, written as plainly as possible: the cluster grows from the hit
    pixel by pixel within 7 x 7. Returns one dictionary per hit, all frames in one list."""
    height, width = frames.shape[1:]
    out = []
    for frame, events in zip(frames.astype(np.float64), hits):
        is_hit = {(int(e) // width, int(e) % width) for e in events}

        def value(r, c):
            return frame[r, c] if edge <= r < height - edge and 0 <= c < width else None

        def low_at(c):
            return cluster_low or (zlp_low if zlp_low is not None and c < zlp_width else low)

        def high_at(c):
            return (zlp_high if zlp_high is not None and c < zlp_width else high) or np.inf

        for r0, c0 in sorted(is_hit):
            cluster, todo = {(r0, c0)}, [(r0, c0)]
            while todo:
                r, c = todo.pop()
                for n in ((r + i, c + j) for i in (-1, 0, 1) for j in (-1, 0, 1)):
                    if n not in cluster and max(abs(n[0] - r0), abs(n[1] - c0)) <= 3 and \
                            value(*n) is not None and value(*n) > low_at(n[1]):
                        cluster.add(n)
                        todo.append(n)
            pixels = np.array(sorted(cluster))
            charge = np.array([frame[r, c] for r, c in pixels])
            covariance = np.cov(pixels.T, aweights=charge, bias=True) if len(pixels) > 1 else np.zeros((2, 2))
            axes = np.sqrt(np.clip(np.linalg.eigvalsh(covariance), 0, None))
            peak = frame[r0, c0]
            others = [(frame[p], p) for p in is_hit & cluster if p != (r0, c0)]
            largest = not any(v > peak or (v == peak and p < (r0, c0)) for v, p in others) and \
                not any(frame[r, c] >= high_at(c) for r, c in pixels)
            block = np.array([[value(r0 + i, c0 + j) or 0.0 for j in (-1, 0, 1)] for i in (-1, 0, 1)])
            block[(block < 0) | (block >= [high_at(c0 + j) for j in (-1, 0, 1)])] = 0
            step = np.array([-1, 0, 1])
            out.append(dict(charge=charge.sum(), peak=peak, size=len(pixels), hits=1 + len(others),
                            length=axes[1], width=axes[0], largest=largest,
                            open=np.abs(pixels - (r0, c0)).max() == 3,
                            centroid=(step @ block.sum(1) / block.sum(), step @ block.sum(0) / block.sum())))
    return {k: np.array([hit[k] for hit in out]) for k in out[0]}


def reference_patches(frames, hits, side, edge=0):
    """The pixels around every hit, -32768 outside the image."""
    half = side // 2
    out = []
    for frame, events in zip(frames, hits):
        padded = np.full((frame.shape[0] + 2 * half, frame.shape[1] + 2 * half), -32768.0)
        inside = padded[half:half + frame.shape[0], half:half + frame.shape[1]]
        inside[edge:frame.shape[0] - edge] = np.rint(np.clip(frame[edge:frame.shape[0] - edge].astype(np.float64), -32767, 32767))
        for r, c in zip(events // frame.shape[1], events % frame.shape[1]):
            out.append(padded[r:r + side, c:c + side])
    return np.array(out, np.int16)


def add_tracks(frames, seed=2, tracks=6):
    """Electrons that travel sideways: chains of 4 to 9 pixels with uneven charge."""
    rng = np.random.default_rng(seed)
    frames = frames.copy()
    for frame in frames:
        for _ in range(tracks):
            r, c = (int(rng.integers(0, n)) for n in frame.shape)
            step = rng.integers(-1, 2, 2)
            for _ in range(rng.integers(4, 10)):
                if 0 <= r < frame.shape[0] and 0 <= c < frame.shape[1]:
                    frame[r, c] += np.asarray(rng.uniform(40, 250)).astype(frame.dtype)
                r, c = r + int(step[0]) + int(rng.integers(0, 2)), c + int(step[1]) + int(rng.integers(0, 2))
    return frames


def synthetic(shape, dtype, seed=1, electrons=40):
    """Dark noise plus electrons shared between neighbouring pixels, hits on every border, equal
    neighbours (no strict maximum) and a few X-rays."""
    rng = np.random.default_rng(seed)
    n, h, w = shape
    frames = rng.normal(0, 4, shape)
    for frame in frames:
        for r, c in zip(rng.integers(0, h, electrons), rng.integers(0, w, electrons)):
            charge = rng.uniform(40, 120)
            frame[r, c] += charge
            frame[min(r + 1, h - 1), c] += 0.4 * charge
            frame[r, max(c - 1, 0)] += 0.3 * charge
        frame[0, 0] = frame[0, w - 1] = frame[h - 1, 0] = frame[h - 1, w - 1] = 90
        frame[5, 31] = frame[5, 32] = 200          # equal pixels across a 32-column word: neither counts
        frame[9, 31], frame[9, 32] = 150, 151
        frame[h // 2, w // 2] = 5000               # X-ray
    if dtype == "uint16":
        frames = np.clip(frames, 0, None)
    return frames.astype(dtype) if dtype == "float32" else np.rint(frames).astype(dtype)


def run(harness, folder, frames, name, bucket=8, receivers=1, first=1000, missing=-1, **options):
    path = folder / f"{name}.h5"
    data = folder / "frames.bin"
    frames.tofile(data)
    arguments = [str(harness), str(data), str(frames.dtype), str(frames.shape[1]), str(frames.shape[2]),
                 str(bucket), str(receivers), str(first), str(missing), f"path={path}"]
    result = subprocess.run(arguments + [f"{k}={v}" for k, v in options.items()], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = [line.split() for line in result.stdout.strip().splitlines()]
    return path, dict(zip(("frames", "events", "dropped", "overflowed", "incomplete"),
                          map(int, lines[0][1:]))), lines


def read_events(path):
    with h5py.File(path) as f:
        g = f["counted"]
        events, start, count = g["events"][:], g["event_start"][:], g["event_count"][:]
        return g["frame_number"][:], [events[s:s + c] for s, c in zip(start, count)], g["frame_flags"][:], dict(g.attrs)


def same(lists, expected):
    return len(lists) == len(expected) and all(np.array_equal(a, b) for a, b in zip(lists, expected))


def describe(path, skip=()):
    """Every object of a file with its type, shape, layout and attribute types."""
    out = {}
    with h5py.File(path) as f:
        def visit(name, item):
            if any(name.startswith(s) for s in skip):
                return
            attrs = {k: (str(item.attrs.get_id(k).dtype), item.attrs.get_id(k).shape) for k in item.attrs}
            if isinstance(item, h5py.Dataset):
                kind = (str(h5py.check_vlen_dtype(item.dtype) or item.dtype), item.shape, item.maxshape, item.chunks)
            else:
                kind = "group"
            out[name] = (kind, attrs)
        visit("/", f["/"])
        f.visititems(visit)
    return out


def main():
    with tempfile.TemporaryDirectory(prefix="stem_counting_") as tmp:
        folder = Path(tmp)
        harness = build(folder)
        shape = (32, 48, 100)  # width not a multiple of 32

        for dtype in ("float32", "int16", "uint16"):
            frames = synthetic(shape, dtype)
            for method in ("local_max", "threshold"):
                for options in ({"low": 22, "high": 400}, {"low": 22.3, "high": 0},
                                {"low": 22, "high": 400, "edge": 4},
                                {"low": 22, "high": 400, "zlp_width": 37, "zlp_low": 60, "zlp_high": 110}):
                    path, totals, _ = run(harness, folder, frames, "events", method=method, **options)
                    number, lists, flags, attrs = read_events(path)
                    expected = reference(frames, method=method, **options)
                    assert sum(map(len, expected)) > 500
                    assert same(lists, expected), (dtype, method, options)
                    assert np.array_equal(number, np.arange(1000, 1032))
                    assert np.array_equal(flags, np.where(np.arange(32) // 8 == 1, 1, 0))  # bucket 1 incomplete
                    assert totals == dict(frames=32, events=sum(map(len, expected)), dropped=0, overflowed=0, incomplete=1)
                    assert attrs["events"] == totals["events"] and attrs["method"] == method
                    path.unlink()
        print("PASS kernels + events file == NumPy reference (3 sample types, both methods, all options)")

        # Too many hits for the buffer: whole frames are left out and flagged, never cut short.
        frames = synthetic(shape, "float32")
        expected = reference(frames, 22, 400)
        path, totals, _ = run(harness, folder, frames, "overflow", low=22, high=400, max_events=30)
        _, lists, flags, _ = read_events(path)
        lost = (flags & 2) > 0
        assert 0 < lost.sum() < 32 and totals["overflowed"] == lost.sum()
        assert all(np.array_equal(a, b) if not x else len(a) == 0 for a, b, x in zip(lists, expected, lost))
        print("PASS overflowing frames are flagged and empty, the others are complete")

        # A recording stops by itself, and a second one gets the next file.
        path, totals, lines = run(harness, folder, frames, "part_{capture}", low=22, high=400, max_frames=12, sessions=2)
        assert totals["frames"] == 16 and [Path(x[0]).name for x in lines] == ["part_0.h5", "part_1.h5"]
        print("PASS max_frames and consecutive recordings")

        # stempy format, two receivers, a lost bucket, a scan that does not start at a bucket boundary in time.
        big = synthetic((48, 48, 100), "float32", seed=3)
        expected = reference(big, 22, 400)
        path, totals, _ = run(harness, folder, big, "scan", receivers=2, missing=2, low=22, high=400,
                              format="stempy", rows=5, columns=4, per_position=2)
        with h5py.File(path) as f:
            lists = list(f["electron_events/frames"][:])
            assert f["metadata/stem_daqiri"].attrs["scan_frames_missing"] == 8
        want = [e if not 16 <= i < 24 else np.empty(0, np.uint32) for i, e in enumerate(expected[:40])]
        assert same(lists, want)
        print("PASS stempy file: frames at their scan position, lost bucket empty")

        # Converting the event file gives the same stempy file.
        events_path, _, _ = run(harness, folder, big, "for_conversion", receivers=2, missing=2, low=22, high=400)
        converted = folder / "converted.h5"
        counted_to_stempy.convert([events_path], converted, (5, 4), frames_per_position=2)
        with h5py.File(converted) as f:
            assert same(list(f["electron_events/frames"][:]), want)
        assert describe(converted, ("metadata/stem_daqiri",)) == describe(path, ("metadata/stem_daqiri",))
        print("PASS scripts/counting/counted_to_stempy.py == direct stempy file")

        check_shapes(harness, folder)

        if importlib.util.find_spec("stempy") is None:
            print("SKIP comparison with stempy (not installed)")
            return
        compare_with_stempy(harness, folder)


def check_shapes(harness, folder):
    """Centroid, cluster, patch and selection."""
    unit = 0.02
    checked = 0
    for dtype in ("float32", "int16", "uint16"):
        frames = add_tracks(synthetic((16, 48, 100), dtype, seed=11))
        for options in ({"low": 22, "high": 400}, {"low": 30, "high": 0, "cluster_low": 13},
                        {"low": 22, "high": 400, "edge": 4, "zlp_width": 37, "zlp_low": 60, "zlp_high": 110}):
            rule = {k: v for k, v in options.items() if k != "cluster_low"}
            hits = reference(frames, **rule)
            want = reference_shapes(frames, hits, **options)
            keep = {"all": np.ones(len(want["size"]), bool), "clusters": want["largest"]}
            keep["pristine"] = want["largest"] & (want["hits"] == 1) & (want["size"] <= 5) & \
                (np.rint(want["length"] / unit) <= 35)
            assert keep["all"].sum() > keep["clusters"].sum() > keep["pristine"].sum() > 100
            for (select, kept), side in zip(keep.items(), (3, 5, 7)):
                path, totals, _ = run(harness, folder, frames, "shapes", select=select, centroid=1, cluster=1,
                                      patch=side, max_size=5, max_length=0.7, **options)
                frame_of_hit = np.repeat(np.arange(len(hits)), [len(h) for h in hits])
                expected = [h[kept[frame_of_hit == i]] for i, h in enumerate(hits)]
                _, lists, _, attrs = read_events(path)
                assert same(lists, expected), (dtype, options, select)
                assert attrs["select"] == select
                with h5py.File(path) as f:
                    cluster, centroid, patch = (f["counted"][k][:] for k in ("cluster", "centroid", "patch"))
                    assert f["counted/cluster"].attrs["length_unit_pixels"] == unit
                assert len(cluster) == len(centroid) == len(patch) == kept.sum() == totals["events"]
                assert np.allclose(cluster["charge"], want["charge"][kept], rtol=1e-5)
                assert np.array_equal(cluster["peak"], np.rint(np.minimum(want["peak"][kept], 32767)))
                for name in ("size", "hits"):
                    assert np.array_equal(cluster[name], want[name][kept]), name
                for name in ("length", "width"):  # one unit: float rounding
                    assert np.abs(cluster[name] - want[name][kept] / unit).max() <= 0.51, name
                assert np.array_equal(cluster["flags"], want["largest"][kept] + 2 * want["open"][kept])
                assert np.abs(centroid / 128 - want["centroid"][kept]).max() <= 0.51 / 128
                assert np.array_equal(patch, reference_patches(frames, expected, side, options.get("edge", 0)))
                checked += len(cluster)
                if select == "all":
                    # The same selection made afterwards from the file.
                    for later in ("clusters", "pristine"):
                        converted = folder / "selected.h5"
                        counted_to_stempy.convert([path], converted, (4, 4), select=later, max_size=5, max_length=0.7)
                        with h5py.File(converted) as f:
                            assert same(list(f["electron_events/frames"][:]),
                                        [h[keep[later][frame_of_hit == i]] for i, h in enumerate(hits)])
                        converted.unlink()
                path.unlink()
    print(f"PASS centroid, cluster shape, patches and selection == plain Python reference ({checked} hits)")

    # Settings changed between two recordings: more per hit, so fewer hits fit into the same buffers.
    hits = reference(frames, 22, 400)
    path, _, lines = run(harness, folder, frames, "later_{capture}", low=22, high=400, sessions=2, then_patch=7, max_events=1200)
    first, second = (folder / f"later_{i}.h5" for i in (0, 1))
    with h5py.File(first) as a, h5py.File(second) as b:
        assert "patch" not in a["counted"] and np.array_equal(a["counted/events"][:], np.concatenate(hits))
        flags = b["counted/frame_flags"][:]
        stored = [h if not flag & 2 else h[:0] for h, flag in zip(hits, flags)]
        assert 0 < (flags & 2).astype(bool).sum() < len(flags)
        assert np.array_equal(b["counted/patch"][:], reference_patches(frames, stored, 7))
    print("PASS patches switched on at run time, overflow handled")

    # Finer grid: the hit stays within a pixel of where it was, and evened-out offsets fill it evenly.
    path, _, _ = run(harness, folder, frames, "fine", low=22, high=400, centroid=1)
    for even_out in (True, False):
        converted = folder / "fine_out.h5"
        counted_to_stempy.convert([path], converted, (4, 4), upsample=4, even_out=even_out)
        with h5py.File(converted) as f, h5py.File(path) as source:
            fine = np.concatenate(list(f["electron_events/frames"][:]))
            assert f["electron_events/frames"].attrs["Nx"] == 192 and f["electron_events/frames"].attrs["Ny"] == 400
            assert len(fine) == len(source["counted/events"])
            sub = np.bincount(fine % 400 % 4, minlength=4) / len(fine)
        if even_out:
            assert np.abs(sub - 0.25).max() < 0.05, sub
        converted.unlink()
    print("PASS counted_to_stempy.py --upsample")


def event_array(buffer):
    """Copy one event list returned by stempy. stempy 3.4.2 wheels return arrays with stride 0 under
    NumPy 2 (every element reads as the first event); the memory behind them is correct."""
    array = np.asarray(buffer)
    return np.lib.stride_tricks.as_strided(array, (len(array),), (array.itemsize,)).copy()


def compare_with_stempy(harness, folder):
    import stempy
    from stempy import io, _image
    rng = np.random.default_rng(5)
    raw = synthetic((40, 64, 64), "float32", seed=8)
    dark = rng.normal(100, 5, (64, 64)).astype(np.float32)
    raw = np.clip(np.rint(raw + dark), 0, 4095).astype(np.uint16)
    gain = rng.uniform(0.8, 1.2, (64, 64)).astype(np.float32)

    # stempy's own counting, with fixed thresholds.
    options = _image.ElectronCountOptionsClassic()
    options.dark_reference = dark
    options.gain = gain
    options.background_threshold, options.x_ray_threshold = 22.3, 400.7
    options.scan_dimensions = (8, 5)
    reader = io.PyReader(raw, np.arange(40), (8, 5), 32, 40)
    counted = _image.electron_count(reader.begin(), reader.end(), options)
    events = [event_array(position[0]) for position in counted.data]

    corrected = ((raw.astype(np.float32) - dark) * gain).astype(np.float32)
    path, _, _ = run(harness, folder, corrected, "stempy", low=22.3, high=400.7, format="stempy", rows=5, columns=8)
    array = io.load_electron_counts(str(path))
    assert sum(map(len, events)) > 1000
    assert same([a[0] for a in array.data], events)
    print(f"PASS same {sum(map(len, events))} events as stempy {getattr(stempy, '__version__', '')} electron_count (dark, gain, both thresholds)")

    # The file: identical structure to what stempy writes, apart from our extra metadata group.
    metadata = {k: v for k, v in array.metadata.items() if k == "electron_counting"}
    metadata["electron_counting"] = {k: v.item() if hasattr(v, "item") else v for k, v in metadata["electron_counting"].items()}
    data = np.empty((40, 1), object)
    for i, e in enumerate(events):
        data[i, 0] = e
    theirs = folder / "theirs.h5"
    io.SparseArray(data, (5, 8), (64, 64), metadata=metadata).write_to_hdf5(str(theirs))
    ours_layout, their_layout = describe(path, ("metadata/stem_daqiri",)), describe(theirs)
    assert ours_layout == their_layout, {k: (ours_layout.get(k), their_layout.get(k))
                                         for k in set(ours_layout) | set(their_layout)
                                         if ours_layout.get(k) != their_layout.get(k)}
    ours_dense = array.sum(axis=(0, 1))
    assert np.array_equal(ours_dense, io.load_electron_counts(str(theirs)).sum(axis=(0, 1)))
    keys = set(vars_of(counted.metadata))
    assert keys == set(array.metadata["electron_counting"]), keys ^ set(array.metadata["electron_counting"])
    print("PASS stempy loads the file, and its layout equals SparseArray.write_to_hdf5")


    # Thresholds. No dark frame here: stempy subtracts it in uint16 and loses everything below it.
    reader = io.PyReader(raw[:1], np.arange(1), (1, 1), 1, 1)
    result = _image.calculate_thresholds([next(reader)._block], np.zeros_like(dark), 1, 4.0, 10.0, np.ones_like(gain))
    mine = counting_thresholds.thresholds(raw[:1].astype(np.float32))
    assert abs(mine["low"] - result.background_threshold) < 1e-3 and abs(mine["high"] - result.xray_threshold) < 1e-3
    print("PASS scripts/counting/counting_thresholds.py == stempy calculate_thresholds")


def vars_of(metadata):
    return [k for k in dir(metadata) if not k.startswith("_")]


if __name__ == "__main__":
    main()
