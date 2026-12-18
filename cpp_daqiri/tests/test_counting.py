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
    if (session > 0) { output.start(); }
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

        if importlib.util.find_spec("stempy") is None:
            print("SKIP comparison with stempy (not installed)")
            return
        compare_with_stempy(harness, folder)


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
