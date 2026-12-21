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

// Which hits go to the output. A cluster is the set of pixels above the cluster threshold that are
// connected to the hit (sides or corners) inside the kClusterWindow x kClusterWindow pixels around it.
//   kAll       every hit
//   kClusters  one hit per cluster, the largest; an electron that leaves a track gives one hit, not
//              several. Clusters with a pixel >= high are dropped.
//   kPristine  kClusters, and the cluster is small, compact and holds no other hit
enum class CountingSelection { kAll, kClusters, kPristine };

constexpr uint32_t kClusterWindow = 7;
constexpr float kClusterLengthUnit = 0.02f;       // pixels, of CountedCluster::length and width
constexpr float kCentroidUnit = 1.0f / 128.0f;    // pixels, of the centroid offsets
constexpr int16_t kPatchNoPixel = -32768;         // patch entry outside the image

constexpr uint8_t kClusterLargest = 1;  // no larger hit, and no pixel >= high, in the cluster
constexpr uint8_t kClusterOpen = 2;     // reaches the edge of the window: may continue outside

// Shape of the cluster around one hit.
struct CountedCluster {
  float charge;    // sum of its pixels
  int16_t peak;    // value of the hit pixel, rounded
  uint8_t size;    // pixels
  uint8_t hits;    // hits in the cluster, this one included
  uint8_t length;  // rms extent along the longest axis of the charge distribution ...
  uint8_t width;   // ... and across it, both in kClusterLengthUnit
  uint8_t flags;   // kClusterLargest, kClusterOpen
  uint8_t unused;
};
static_assert(sizeof(CountedCluster) == 12, "CountedCluster is a file format");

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
  float cluster_low = 0.0f;         // pixels above this belong to a cluster
  float zlp_cluster_low = 0.0f;
  CountingSelection select = CountingSelection::kAll;
  uint32_t pristine_max_size = 0;
  uint32_t pristine_max_length = 0;  // in kClusterLengthUnit
};

// Where the results go (device memory, `capacity` hits each). Null = not wanted.
struct CountingOutput {
  uint32_t capacity = 0;
  uint32_t* events = nullptr;          // row * width + column
  CountedCluster* clusters = nullptr;
  int8_t* centroids = nullptr;         // 2 per hit: row, column offset from the hit pixel
  int16_t* patches = nullptr;          // patch * patch pixels per hit, rounded values
  uint32_t patch = 0;                  // 3, 5 or 7
};

float counting_low_limit(double low);    // largest float <= low
float counting_high_limit(double high);  // smallest float >= high

// One scratch set per CUDA stream (= per receiver). Buffers are reused by consecutive buckets.
struct CountingScratch {
  uint32_t* mask = nullptr;        // frames * height * words_per_row, bit c = column c is a hit
  uint32_t* selected = nullptr;    // the same after the selection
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
// and, within a frame, ascending (stempy's order); entry k of the other outputs belongs to the same
// hit. frame_offsets (pinned host, frames + 1 values) receives the first event of every frame; the
// last value is the total, which may exceed output.capacity: events beyond the capacity are not
// stored, and the caller must discard the frames they belong to.
//
// Centroid: centre of gravity of the 3 x 3 pixels around the hit. Negative values and values >= high
// count as 0, so the offset is always below 0.75 pixels.
void stem_count_electrons(const void* input, SampleType input_type, uint32_t frames,
                          uint32_t height, uint32_t width, const CountingLimits& limits,
                          const CountingScratch& scratch, const CountingOutput& output,
                          uint32_t* frame_offsets, cudaStream_t stream);

}  // namespace stem
