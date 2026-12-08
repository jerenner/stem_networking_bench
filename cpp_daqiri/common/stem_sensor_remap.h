/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

// Sensor remap: the full permutation between the native receiver frame (tile
// gather order) and the sensor image, applied in the tile gather as the very
// first operation (as if the FPGA did it). Tables are generated offline from
// gui/sensor_column_map.json by scripts/make_receiver_remap.py.
//
//   col[native_column]   -> sensor column (a permutation of 0..3839)
//   vflip[sensor_column] -> 1: this column is flipped vertically (row 1023-r),
//                           applied after the row orientation of the gather
//
// The four ZLP read passes stay side by side (columns 0..767), each permuted
// identically; the core block stays at columns 768..3839.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "stem_packet.h"

namespace stem {

struct SensorRemap {
  std::string name;
  std::string description;
  std::vector<uint16_t> col;   // FRAME_WIDTH entries, native -> sensor column
  std::vector<uint8_t> vflip;  // FRAME_WIDTH entries, indexed by sensor column
  uint64_t hash = 0;           // FNV-1a 64 over col (LE uint16) then vflip

  static uint64_t compute_hash(const std::vector<uint16_t>& col,
                               const std::vector<uint8_t>& vflip) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](uint8_t byte) {
      h ^= byte;
      h *= 1099511628211ull;
    };
    for (uint16_t c : col) {
      mix(static_cast<uint8_t>(c & 0xff));
      mix(static_cast<uint8_t>(c >> 8));
    }
    for (uint8_t f : vflip) { mix(f); }
    return h;
  }

  // Throws std::runtime_error unless the tables describe a valid permutation.
  void validate() const {
    if (col.size() != FRAME_WIDTH || vflip.size() != FRAME_WIDTH) {
      throw std::runtime_error("sensor remap '" + name + "': tables must have " +
                               std::to_string(FRAME_WIDTH) + " entries");
    }
    std::vector<uint8_t> seen(FRAME_WIDTH, 0);
    for (uint16_t c : col) {
      if (c >= FRAME_WIDTH || seen[c]) {
        throw std::runtime_error("sensor remap '" + name +
                                 "': col is not a permutation of 0.." +
                                 std::to_string(FRAME_WIDTH - 1));
      }
      seen[c] = 1;
    }
    for (uint8_t f : vflip) {
      if (f > 1) { throw std::runtime_error("sensor remap '" + name + "': vflip must be 0/1"); }
    }
    // Structure the receiver relies on: the ZLP block (native and sensor columns 0..767) stays a block, and the BLR groups (4 columns in
    // the ZLP, 16 in the core) stay whole: each native group lands in ONE aligned sensor group, flipped uniformly.
    constexpr uint32_t kZlp = 768, kZlpGroup = 4, kCoreGroup = 16;
    for (uint32_t n = 0; n < FRAME_WIDTH; ++n) {
      if ((n < kZlp) != (col[n] < kZlp)) {
        throw std::runtime_error("sensor remap '" + name + "': the ZLP block (columns 0..767) must map onto itself");
      }
    }
    const auto check_groups = [&](uint32_t begin, uint32_t end, uint32_t width) {
      for (uint32_t g = begin; g < end; g += width) {
        const uint32_t sensor_group = col[g] / width;
        for (uint32_t k = 0; k < width; ++k) {
          if (col[g + k] / width != sensor_group) {
            throw std::runtime_error("sensor remap '" + name + "': a " + std::to_string(width) +
                                     "-column BLR group is split by the map (native column " + std::to_string(g + k) + ")");
          }
        }
        for (uint32_t k = 1; k < width; ++k) {
          if (vflip[sensor_group * width + k] != vflip[sensor_group * width]) {
            throw std::runtime_error("sensor remap '" + name + "': vflip is not uniform inside a BLR group");
          }
        }
      }
    };
    check_groups(0, kZlp, kZlpGroup);
    check_groups(kZlp, FRAME_WIDTH, kCoreGroup);
  }

  // Host-side equivalent of the gather's placement of a NATIVE-oriented frame
  // (rows already oriented, columns in native order) into sensor order.
  template <typename T>
  void apply_to_frame(const T* in, T* out) const {
    for (uint32_t row = 0; row < FRAME_HEIGHT; ++row) {
      for (uint32_t c = 0; c < FRAME_WIDTH; ++c) {
        const uint32_t dest_col = col[c];
        const uint32_t dest_row = vflip[dest_col] ? FRAME_HEIGHT - 1 - row : row;
        out[static_cast<size_t>(dest_row) * FRAME_WIDTH + dest_col] =
            in[static_cast<size_t>(row) * FRAME_WIDTH + c];
      }
    }
  }
};

}  // namespace stem
