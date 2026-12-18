/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "stem_samples.h"

namespace stem {

// Electron counting on the GPU: frames in, a sorted list of hit pixels out.
//
// kLocalMax is the stempy method (stempy::electronCount / maximalPoints): pixels <= low or >= high
// become zero, then every pixel strictly greater than all of its (up to eight) neighbours is one
// electron. kThreshold counts every pixel with low < value < high, so an electron whose charge is
// shared by several pixels is counted several times.
enum class CountingMethod { kThreshold, kLocalMax };

// Thresholds as the kernel compares them. make_counting_limits() rounds the double thresholds so
// that a float comparison decides exactly like stempy's double comparison.
struct CountingLimits {
  float low = 0.0f;        // columns >= split_column
  float high = 0.0f;
  float zlp_low = 0.0f;    // columns < split_column (EELS zero-loss lane); unused when it is 0
  float zlp_high = 0.0f;
  uint32_t split_column = 0;
  uint32_t excluded_edge_rows = 0;  // rows at the top and bottom edge that are not image rows
  bool local_max = true;
};

float counting_low_limit(double low);    // largest float <= low
float counting_high_limit(double high);  // smallest float >= high

// One scratch set per CUDA stream (= per receiver). Buffers are reused by consecutive buckets.
struct CountingScratch {
  uint32_t* mask = nullptr;        // frames * height * words_per_row, bit c = column c is a hit
  uint32_t* row_counts = nullptr;  // frames * height + 1
  uint32_t* row_offsets = nullptr; // frames * height + 1, exclusive prefix sum of row_counts
  void* scan_temp = nullptr;
  size_t scan_temp_bytes = 0;
};

constexpr uint32_t counting_words_per_row(uint32_t width) { return (width + 31) / 32; }

void allocate_counting_scratch(CountingScratch& scratch, uint32_t max_frames,
                               uint32_t height, uint32_t width);
void free_counting_scratch(CountingScratch& scratch);

// Queues the counting of one bucket on `stream`. events[k] = row * width + column, ordered by frame
// and, within a frame, ascending (stempy's order). frame_offsets (pinned host, frames + 1 values)
// receives the first event of every frame; the last value is the total, which may exceed `capacity`:
// events beyond the capacity are not stored, and the caller must discard the frames they belong to.
void stem_count_electrons(const void* input, SampleType input_type, uint32_t frames,
                          uint32_t height, uint32_t width, const CountingLimits& limits,
                          const CountingScratch& scratch, uint32_t* events, uint32_t capacity,
                          uint32_t* frame_offsets, cudaStream_t stream);

}  // namespace stem
