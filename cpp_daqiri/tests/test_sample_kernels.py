#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-emulate actual CUDA kernel bodies; not a CUDA build or timing test.

Only thread/block indexing is emulated. Scalar algorithms are extracted from
stem_kernels.cu so these checks cannot silently test a second implementation.
Requires a C++17 host compiler, no GPU or Python packages.
"""

import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


COMMON = Path(__file__).resolve().parents[1] / "common"


def kernel_body(source, name):
    match = re.search(
        rf"(?:template\s*<[^>]+>\s*)?__(?:global|device)__[^{{;]*\b{name}\s*\(",
        source,
    )
    if match is None:
        raise AssertionError(f"kernel definition not found: {name}")
    # Skip default argument initializers such as FrameRowFlips{} before
    # looking for the function body.
    signature_end = match.end()
    depth = 1
    while depth:
        depth += (source[signature_end] == "(") - (source[signature_end] == ")")
        signature_end += 1
    start = source.index("{", signature_end)
    depth = 1
    end = start + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return (source[match.start():end].replace("__global__", "")
            .replace("__device__", "").replace("__forceinline__", "inline"))


HARNESS = r'''
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "stem_kernels.h"

struct Index { uint32_t x = 0; };
Index blockIdx, threadIdx, blockDim{256}, gridDim{1};
template <typename F> void launch(uint32_t blocks, F function) {
  gridDim.x = blocks;
  for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
    for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) { function(); }
  }
}
void require(bool condition) {
  if (!condition) { throw std::runtime_error("emulated sample kernel mismatch"); }
}
namespace stem {
// KERNELS
}

int main(int argc, char** argv) {
  using namespace stem;
  constexpr uint32_t pixels = FRAME_HEIGHT * FRAME_WIDTH;
  constexpr uint32_t headers = 106;
  // Exercise all spatial tile shapes, both halves, offset headers, and the
  // legacy duplicate-prefix option without touching header bytes.
  for (uint32_t tile : {0u, 168u, 192u, 959u}) {
    for (bool duplicate : {false, true}) {
      std::vector<uint16_t> packet(headers / 2 + TILE_SAMPLES, 0x5a5a);
      for (uint32_t i = 0; i < TILE_SAMPLES; ++i) {
        packet[headers / 2 + i] = static_cast<uint16_t>(i | 0xa000);
      }
      uint8_t* ptr = reinterpret_cast<uint8_t*>(packet.data());
      PacketPlacement placement{0, static_cast<uint16_t>(tile), 1, 1};
      std::vector<int16_t> signed_output(2 * pixels, 0);
      std::vector<uint16_t> unsigned_output(2 * pixels, 0);
      uint32_t row, col, h, w;
      require(tile_geometry(tile, row, col, h, w));
      const uint16_t payload_bytes = duplicate ? 7680 : 8192;
      launch(1, [&] {
        stem_gather_tile_packets_by_placement_kernel<true>(
            &ptr, &placement, reinterpret_cast<uint8_t*>(signed_output.data()),
            payload_bytes, headers, 1, 2, FRAME_HEIGHT, FRAME_WIDTH, duplicate, FrameRowFlips{});
        stem_gather_tile_packets_by_placement_kernel<false>(
            &ptr, &placement, reinterpret_cast<uint8_t*>(unsigned_output.data()),
            payload_bytes, headers, 1, 2, FRAME_HEIGHT, FRAME_WIDTH, duplicate, FrameRowFlips{});
      });
      for (uint32_t i = 0; i < TILE_SAMPLES; ++i) {
        const auto src = i >= payload_bytes / 2 ? i - payload_bytes / 2 : i;
        const auto index = pixels + (row + i / w) * FRAME_WIDTH + col + i % w;
        require(signed_output[index] == (src < 2048 ? int(src) : int(src) - 4096));
        require(unsigned_output[index] == static_cast<uint16_t>(src | 0xa000));
      }
      require(std::count_if(signed_output.begin(), signed_output.end(),
                           [](int16_t x) { return x != 0; }) ==
              (duplicate ? TILE_SAMPLES - 2 : TILE_SAMPLES - 1));
      require(packet.front() == 0x5a5a);
    }
  }

  // Full-frame gather checks ensure flips cross tile boundaries without holes
  // or collisions. Distinct row/column values catch accidental per-tile flips.
  for (bool top : {false, true}) {
    for (bool bottom : {false, true}) {
      const uint16_t header_bytes = top ? 0 : headers;  // HDS / non-HDS payload offsets.
      std::vector<std::vector<uint16_t>> packets(FULL_FRAME_TILE_PACKETS);
      std::vector<uint8_t*> pointers(FULL_FRAME_TILE_PACKETS);
      std::vector<PacketPlacement> placements(FULL_FRAME_TILE_PACKETS);
      for (uint32_t tile = 0; tile < FULL_FRAME_TILE_PACKETS; ++tile) {
        uint32_t row, col, h, w;
        require(tile_geometry(tile, row, col, h, w));
        packets[tile].resize(header_bytes / 2 + TILE_SAMPLES, 0x5a5a);
        for (uint32_t i = 0; i < TILE_SAMPLES; ++i) {
          packets[tile][header_bytes / 2 + i] = static_cast<uint16_t>(
              (((row + i / w) * 3 + col + i % w) % 4096) | 0xa000);
        }
        pointers[tile] = reinterpret_cast<uint8_t*>(packets[tile].data());
        placements[tile] = {0, static_cast<uint16_t>(tile), 1, 1};
      }
      std::vector<int16_t> signed_frame(2 * pixels);
      std::vector<uint16_t> unsigned_frame(2 * pixels);
      launch(FULL_FRAME_TILE_PACKETS, [&] {
        stem_gather_tile_packets_by_placement_kernel<true, true>(
            pointers.data(), placements.data(), reinterpret_cast<uint8_t*>(signed_frame.data()),
            8192, header_bytes, FULL_FRAME_TILE_PACKETS, 2, FRAME_HEIGHT, FRAME_WIDTH, false,
            FrameRowFlips{top, bottom});
        stem_gather_tile_packets_by_placement_kernel<false, true>(
            pointers.data(), placements.data(), reinterpret_cast<uint8_t*>(unsigned_frame.data()),
            8192, header_bytes, FULL_FRAME_TILE_PACKETS, 2, FRAME_HEIGHT, FRAME_WIDTH, false,
            FrameRowFlips{top, bottom});
      });
      for (uint32_t row = 0; row < FRAME_HEIGHT; ++row) {
        const uint32_t dest = top && row >= 32 && row < 512 ? 543 - row
            : bottom && row >= 512 ? (row < 544 ? 1535 - row : row - 32) : row;
        for (uint32_t col = 0; col < FRAME_WIDTH; ++col) {
          const uint32_t raw = (row * 3 + col) % 4096;
          const uint32_t index = pixels + dest * FRAME_WIDTH + col;
          require(signed_frame[index] == (raw < 2048 ? int(raw) : int(raw) - 4096));
          require(unsigned_frame[index] == (raw | 0xa000));
          require(signed_frame[row * FRAME_WIDTH + col] == 0);
        }
      }
    }
  }

  constexpr uint32_t frames = 3, height = 8, width = 4, size = height * width;
  std::vector<int16_t> input(frames * size);
  std::vector<float> float_input(input.size()), dark(size), valid(size, 1);
  for (uint32_t i = 0; i < input.size(); ++i) {
    input[i] = static_cast<int16_t>(int(i % 17) - 8);
    float_input[i] = input[i];
  }
  for (uint32_t i = 0; i < size; ++i) { dark[i] = float(i % 5) / 2; }
  valid[7] = 0;
  // Every toggle combination, including negative BLR edge references.
  for (bool subtract_dark : {false, true}) {
    for (bool apply_blr : {false, true}) {
      std::vector<float> baseline(frames * 2 * 2), baseline_float(baseline.size());
      launch(1, [&] {
        stem_compute_blr_baseline_kernel(input.data(), dark.data(), baseline.data(),
            frames, height, width, 1, 0, 2, 2, 2, 1, 2, subtract_dark);
        stem_compute_blr_baseline_kernel(float_input.data(), dark.data(), baseline_float.data(),
            frames, height, width, 1, 0, 2, 2, 2, 1, 2, subtract_dark);
      });
      require(baseline == baseline_float);
      // BLR window: blr_rows=2 rows after skipping blr_edge_skip rows at the detector edge of each half
      // (top: rows skip..skip+1, bottom: rows height-skip-2 .. height-skip-1), checked against a plain CPU average.
      for (uint32_t skip : {0u, 1u}) {
        std::vector<float> win(frames * 2 * 2);
        launch(1, [&] {
          stem_compute_blr_baseline_kernel(input.data(), dark.data(), win.data(),
              frames, height, width, 2, skip, 2, 2, 2, 1, 2, subtract_dark);
        });
        for (uint32_t f = 0; f < frames; ++f) {
          for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t row0 = half == 0 ? skip : height - skip - 2;
            for (uint32_t bin = 0; bin < 2; ++bin) {
              float sum = 0;
              for (uint32_t r = row0; r < row0 + 2; ++r) {
                for (uint32_t c = bin * 2; c < bin * 2 + 2; ++c) {
                  sum += float(input[f * size + r * width + c]) - (subtract_dark ? dark[r * width + c] : 0.0f);
                }
              }
              require(win[(f * 2 + half) * 2 + bin] == sum / 4.0f);
            }
          }
        }
      }
      std::vector<float> corrected(input.size()), mean(size);
      launch(1, [&] {
        stem_correct_with_blr_and_mean_kernel(input.data(), dark.data(), baseline.data(),
            corrected.data(), mean.data(), frames, height, width, 2, 2, 2, 1, 2,
            subtract_dark, apply_blr, true);
      });
      for (uint32_t pixel = 0; pixel < size; ++pixel) {
        const auto row = pixel / width, col = pixel % width;
        float sum = 0;
        for (uint32_t f = 0; f < frames; ++f) {
          const float expected = input[f * size + pixel] -
              (subtract_dark ? dark[pixel] : 0) -
              (apply_blr ? baseline[f * 4 + (row / 4) * 2 + col / 2] : 0);
          require(corrected[f * size + pixel] == expected);
          sum += expected;
        }
        require(mean[pixel] == sum / frames);
      }
      const auto before_mask = corrected;
      launch(1, [&] {
        stem_apply_dynamic_and_valid_pixel_mask_float_kernel(corrected.data(),
            mean.data(), valid.data(), frames, height, width, 3, 1, 5, 1, true, true, true);
      });
      for (uint32_t pixel = 0; pixel < size; ++pixel) {
        const auto row = pixel / width, col = pixel % width;
        bool zero = valid[pixel] == 0;
        const uint32_t lo = row < 4 ? 1 : 4, hi = row < 4 ? 4 : 7;
        if (!zero && row >= lo && row < hi) {
          std::vector<float> window;
          for (uint32_t r = std::max(row > 0 ? row - 1 : 0, lo);
               r < std::min(row + 2, hi); ++r) { window.push_back(mean[r * width + col]); }
          std::sort(window.begin(), window.end());
          zero = std::fabs(mean[pixel] - window[window.size() / 2]) > 5;
        }
        for (uint32_t f = 0; f < frames; ++f) {
          require(corrected[f * size + pixel] ==
                  (zero ? 0 : before_mask[f * size + pixel]));
        }
      }
    }
  }
  // Raw and dark-subtracted live views must not reinterpret negative samples.
  for (bool subtract_dark : {false, true}) {
    for (bool threshold : {false, true}) {
      std::vector<float> representative(size), sums(size);
      launch(1, [&] {
        stem_extract_representative_and_sum_kernel(input.data(), dark.data(),
            representative.data(), sums.data(), frames, size, width, 1,
            subtract_dark, threshold, 2, -2, 1, nullptr, nullptr, nullptr);  // accumulator, cumulative, zero_bits unused here
      });
      for (uint32_t pixel = 0; pixel < size; ++pixel) {
        float sum = 0;
        for (uint32_t f = 0; f < frames; ++f) {
          float value = input[f * size + pixel] - (subtract_dark ? dark[pixel] : 0);
          if (threshold && value <= (pixel % width < 2 ? -2 : 1)) { value = 0; }
          if (f == 1) { require(representative[pixel] == value); }
          sum += value;
        }
        require(sums[pixel] == sum);
      }
    }
  }
  // Sensor remap (argv: tables.bin out_remap.bin out_plain.bin): gather one full frame with and without
  // the remap tables (native row orientation both times); the Python side checks the relation.
  if (argc == 4) {
    std::vector<uint16_t> remap_col(FRAME_WIDTH);
    std::vector<uint8_t> remap_vflip(FRAME_WIDTH);
    {
      FILE* in = std::fopen(argv[1], "rb");
      require(in != nullptr);
      require(std::fread(remap_col.data(), 2, FRAME_WIDTH, in) == FRAME_WIDTH);
      require(std::fread(remap_vflip.data(), 1, FRAME_WIDTH, in) == FRAME_WIDTH);
      std::fclose(in);
    }
    std::vector<std::vector<uint16_t>> packets(FULL_FRAME_TILE_PACKETS);
    std::vector<uint8_t*> pointers(FULL_FRAME_TILE_PACKETS);
    std::vector<PacketPlacement> placements(FULL_FRAME_TILE_PACKETS);
    for (uint32_t tile = 0; tile < FULL_FRAME_TILE_PACKETS; ++tile) {
      uint32_t row, col, h, w;
      require(tile_geometry(tile, row, col, h, w));
      packets[tile].resize(TILE_SAMPLES);
      for (uint32_t i = 0; i < TILE_SAMPLES; ++i) {
        packets[tile][i] = static_cast<uint16_t>(((row + i / w) * 7 + (col + i % w) * 13) % 4096);
      }
      pointers[tile] = reinterpret_cast<uint8_t*>(packets[tile].data());
      placements[tile] = {0, static_cast<uint16_t>(tile), 0, 1};
    }
    for (int variant = 0; variant < 2; ++variant) {
      std::vector<int16_t> frame(pixels, 0);
      launch(FULL_FRAME_TILE_PACKETS, [&] {
        stem_gather_tile_packets_by_placement_kernel<true, true>(
            pointers.data(), placements.data(), reinterpret_cast<uint8_t*>(frame.data()), 8192, 0,
            FULL_FRAME_TILE_PACKETS, 1, FRAME_HEIGHT, FRAME_WIDTH, false, fpga_detector_row_flips(),
            variant == 0 ? remap_col.data() : nullptr, variant == 0 ? remap_vflip.data() : nullptr);
      });
      FILE* out = std::fopen(argv[2 + variant], "wb");
      require(out != nullptr);
      require(std::fwrite(frame.data(), 2, pixels, out) == pixels);
      std::fclose(out);
    }
    return 0;
  }
  std::cout << "PASS actual gather/BLR/correction/mean/mask/preview CUDA bodies (CPU emulation)\n";
}
'''


def run_remap_check(binary, tmp):
    """Gather a full frame through the emulated kernel with the generated H5 / 10c remap tables."""
    import json
    import numpy as np
    sys_path = str(Path(__file__).resolve().parents[1] / "scripts")
    import sys
    sys.path.insert(0, sys_path)
    import make_receiver_remap as mrr
    with open(mrr.DEFAULT_MAP_FILE) as handle:
        data = json.load(handle)
    for name in ["10c-site1-H5", "10c"]:
        col, vflip = mrr.build_remap(data[name])
        (tmp / "tables.bin").write_bytes(col.astype("<u2").tobytes() + vflip.astype(np.uint8).tobytes())
        subprocess.run([str(binary), str(tmp / "tables.bin"), str(tmp / "remap.bin"), str(tmp / "plain.bin")], check=True)
        remap = np.fromfile(tmp / "remap.bin", dtype="<i2").reshape(1024, 3840)
        plain = np.fromfile(tmp / "plain.bin", dtype="<i2").reshape(1024, 3840)
        expected = mrr.apply_remap(plain, col, vflip)
        assert np.array_equal(remap, expected), f"remap gather mismatch for {name}"
        assert np.count_nonzero(remap) > 0.99 * remap.size, np.count_nonzero(remap)
    print("PASS sensor remap gather (CPU emulation) == NumPy reference for 10c-site1-H5 and 10c")


def main():
    source = (COMMON / "stem_kernels.cu").read_text()
    names = ["tile_geometry", "stem_gather_tile_packets_by_placement_kernel",
             "stem_compute_blr_baseline_kernel", "stem_correct_with_blr_and_mean_kernel",
             "stem_median_from_small_window", "stem_apply_dynamic_and_valid_pixel_mask_float_kernel",
             "stem_extract_representative_and_sum_kernel"]
    bodies = "\n".join(kernel_body(source, name) for name in names)
    with tempfile.TemporaryDirectory(prefix="stem_sample_kernels_") as tmp:
        path = Path(tmp)
        (path / "cuda_runtime.h").write_text("#pragma once\nusing cudaStream_t = void*;\n")
        (path / "test.cpp").write_text(HARNESS.replace("// KERNELS", bodies))
        command = shlex.split(os.environ.get("CXX", "c++"))
        command += ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O1",
                    "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
                    "-I", tmp, "-I", str(COMMON), str(path / "test.cpp"),
                    "-o", str(path / "test")]
        subprocess.run(command, check=True)
        subprocess.run([str(path / "test")], check=True)
        run_remap_check(path / "test", path)


if __name__ == "__main__":
    main()
