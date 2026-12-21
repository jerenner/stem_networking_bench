/* SPDX-License-Identifier: Apache-2.0
 *
 * Electron counting kernels (see stem_counting.h). Three steps on the GPU:
 *   1. one bit per pixel: is it a hit? plus the number of hits of every row;
 *   2. exclusive prefix sum of the row counts = where each row's hits go in the output list;
 *   3. write the hit pixels of every row at its offset.
 * If asked for, a selection by cluster shape removes hits between 1 and 2, and a last step looks at
 * the pixels around every hit in the list (centroid, cluster shape, patch).
 * The list comes out sorted without a sort, and the total is exact even if the output is too small.
 */
#include "stem_counting.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include <cub/cub.cuh>

namespace stem {
namespace {

void check_counting(cudaError_t status, const char* operation) {
  if (status == cudaSuccess) { return; }
  throw std::runtime_error(std::string("electron counting: ") + operation + ": " +
                           cudaGetErrorString(status));
}

uint32_t counting_blocks(uint64_t items, uint32_t threads) {
  const uint64_t blocks = (items + threads - 1) / threads;
  return static_cast<uint32_t>(blocks > 65535ULL ? 65535ULL : blocks);
}

}  // namespace

float counting_low_limit(double low) {
  const float value = static_cast<float>(low);
  return static_cast<double>(value) > low
             ? std::nextafter(value, -std::numeric_limits<float>::infinity()) : value;
}

float counting_high_limit(double high) {
  if (high >= std::numeric_limits<float>::max()) { return std::numeric_limits<float>::infinity(); }
  const float value = static_cast<float>(high);
  return static_cast<double>(value) < high
             ? std::nextafter(value, std::numeric_limits<float>::infinity()) : value;
}

// Pixel value after the two thresholds. Pixels outside the image (frame border, excluded rows)
// return -1, which is below every thresholded value, so they never suppress a neighbour.
template <typename InputT>
__device__ __forceinline__ float counting_value(const InputT* frame, int32_t row, int32_t column,
                                                int32_t first_row, int32_t end_row, int32_t width,
                                                CountingLimits limits) {
  if (row < first_row || row >= end_row || column < 0 || column >= width) { return -1.0f; }
  const float value = static_cast<float>(
      frame[static_cast<uint64_t>(row) * static_cast<uint32_t>(width) + static_cast<uint32_t>(column)]);
  const bool zlp = static_cast<uint32_t>(column) < limits.split_column;
  const float low = zlp ? limits.zlp_low : limits.low;
  const float high = zlp ? limits.zlp_high : limits.high;
  return value > low && value < high ? value : 0.0f;
}

// Is this pixel a hit? Most pixels fail the thresholds, and only the few that pass look at their
// eight neighbours, so the search costs little more than plain thresholding on sparse frames.
template <typename InputT>
__device__ __forceinline__ bool counting_is_hit(const InputT* frame, int32_t row, int32_t column,
                                                int32_t first_row, int32_t end_row, int32_t width,
                                                CountingLimits limits) {
  const float middle = counting_value(frame, row, column, first_row, end_row, width, limits);
  if (!(middle > 0.0f)) { return false; }
  if (!limits.local_max) { return true; }
  for (int32_t r = row - 1; r <= row + 1; ++r) {
    for (int32_t c = column - 1; c <= column + 1; ++c) {
      if (r == row && c == column) { continue; }
      if (!(middle > counting_value(frame, r, c, first_row, end_row, width, limits))) { return false; }
    }
  }
  return true;
}

// Each thread handles 32 columns of one row: one word of the hit mask.
template <typename InputT>
__global__ void stem_count_mask_kernel(const InputT* input, uint32_t frames, uint32_t height,
                                       uint32_t width, CountingLimits limits, uint32_t* mask,
                                       uint32_t* row_counts) {
  const uint32_t words_per_row = (width + 31) / 32;
  const uint32_t total_words = frames * height * words_per_row;
  const uint32_t stride = blockDim.x * gridDim.x;
  const int32_t first_row = static_cast<int32_t>(limits.excluded_edge_rows);
  const int32_t end_row = static_cast<int32_t>(height - limits.excluded_edge_rows);
  const int32_t columns = static_cast<int32_t>(width);
  for (uint32_t word = blockIdx.x * blockDim.x + threadIdx.x; word < total_words; word += stride) {
    const uint32_t global_row = word / words_per_row;
    const uint32_t frame_index = global_row / height;
    const int32_t row = static_cast<int32_t>(global_row - frame_index * height);
    const int32_t first_column = static_cast<int32_t>((word - global_row * words_per_row) * 32);
    const InputT* frame = input + static_cast<uint64_t>(frame_index) * height * width;
    uint32_t bits = 0;
    if (row >= first_row && row < end_row) {
      const int32_t end_column = first_column + 32 < columns ? first_column + 32 : columns;
      for (int32_t column = first_column; column < end_column; ++column) {
        if (counting_is_hit(frame, row, column, first_row, end_row, columns, limits)) {
          bits |= 1u << (column - first_column);
        }
      }
    }
    mask[word] = bits;
    if (bits != 0) { atomicAdd(&row_counts[global_row], static_cast<uint32_t>(__popc(bits))); }
  }
}

template <typename InputT>
void launch_count_mask(const InputT* input, uint32_t frames, uint32_t height, uint32_t width,
                       const CountingLimits& limits, const CountingScratch& scratch,
                       cudaStream_t stream) {
  const uint32_t threads = 256;
  const uint32_t blocks = counting_blocks(
      static_cast<uint64_t>(frames) * height * counting_words_per_row(width), threads);
  stem_count_mask_kernel<InputT><<<blocks, threads, 0, stream>>>(
      input, frames, height, width, limits, scratch.mask, scratch.row_counts);
  check_counting(cudaGetLastError(), "launch hit search");
}

// The pixels around one hit: the image row and column range, thresholds and hit mask it needs.
template <typename InputT>
struct HitNeighbourhood {
  const InputT* frame;
  const uint32_t* mask;  // hit mask of this frame
  int32_t first_row, end_row, width;
  CountingLimits limits;

  __device__ bool inside(int32_t row, int32_t column) const {
    return row >= first_row && row < end_row && column >= 0 && column < width;
  }
  __device__ float value(int32_t row, int32_t column) const {
    return static_cast<float>(frame[static_cast<uint64_t>(row) * static_cast<uint32_t>(width) +
                                    static_cast<uint32_t>(column)]);
  }
  __device__ float cluster_low(int32_t column) const {
    return static_cast<uint32_t>(column) < limits.split_column ? limits.zlp_cluster_low
                                                               : limits.cluster_low;
  }
  __device__ float high(int32_t column) const {
    return static_cast<uint32_t>(column) < limits.split_column ? limits.zlp_high : limits.high;
  }
  __device__ bool is_hit(int32_t row, int32_t column) const {
    const uint32_t words_per_row = (static_cast<uint32_t>(width) + 31) / 32;
    const uint32_t c = static_cast<uint32_t>(column);
    return ((mask[static_cast<uint32_t>(row) * words_per_row + c / 32] >> (c % 32)) & 1u) != 0;
  }
};

// The cluster of the hit at (row, column). The window is one 64-bit word, 8 bits per row of which the
// last one stays 0, so growing the cluster by one pixel in all directions takes three shifts. The
// window is read ring by ring from the hit outwards, and only as long as the cluster reaches the last
// ring: most electrons cover one to three pixels.
template <typename InputT>
__device__ CountedCluster counting_cluster(const HitNeighbourhood<InputT>& near, int32_t row,
                                           int32_t column) {
  const int32_t half = static_cast<int32_t>(kClusterWindow) / 2;
  uint64_t cluster = 1ULL << (half * 8 + half), above = cluster;
  bool open = true;  // reaches the last ring that was read
  for (int32_t ring = 1; ring <= half && open; ++ring) {
    uint64_t edge = 0;
    for (int32_t dr = -ring; dr <= ring; ++dr) {
      // All columns in the first and last row of the ring, two in the others.
      const int32_t step = dr == -ring || dr == ring ? 1 : 2 * ring;
      for (int32_t dc = -ring; dc <= ring; dc += step) {
        const uint64_t bit = 1ULL << ((half + dr) * 8 + half + dc);
        edge |= bit;
        if (near.inside(row + dr, column + dc) &&
            near.value(row + dr, column + dc) > near.cluster_low(column + dc)) {
          above |= bit;
        }
      }
    }
    uint64_t before = 0;
    while (cluster != before) {
      before = cluster;
      uint64_t grown = cluster | (cluster << 1) | (cluster >> 1);
      grown |= (grown << 8) | (grown >> 8);
      cluster |= grown & above;
    }
    open = (cluster & edge) != 0;
  }

  const float peak = near.value(row, column);
  float charge = 0.0f, sum_r = 0.0f, sum_c = 0.0f, sum_rr = 0.0f, sum_cc = 0.0f, sum_rc = 0.0f;
  uint32_t size = 0, hits = 0;
  bool largest = true;
  for (uint64_t left = cluster; left != 0; left &= left - 1) {
    const int32_t bit = __ffsll(static_cast<long long>(left)) - 1;
    const int32_t pixel_r = bit / 8 - half, pixel_c = bit % 8 - half;
    const float value = near.value(row + pixel_r, column + pixel_c);
    const float dr = static_cast<float>(pixel_r), dc = static_cast<float>(pixel_c);
    ++size;
    charge += value;
    sum_r += value * dr;
    sum_c += value * dc;
    sum_rr += value * dr * dr;
    sum_cc += value * dc * dc;
    sum_rc += value * dr * dc;
    if (value >= near.high(column + pixel_c)) { largest = false; }
    if (near.is_hit(row + pixel_r, column + pixel_c)) {
      ++hits;
      // Of two equally large hits the first one in the image counts as the largest.
      const bool earlier = pixel_r < 0 || (pixel_r == 0 && pixel_c < 0);
      if (value > peak || (value == peak && earlier)) { largest = false; }
    }
  }
  // Principal axes of the charge distribution.
  const float mean_r = sum_r / charge, mean_c = sum_c / charge;
  const float var_r = sum_rr / charge - mean_r * mean_r;
  const float var_c = sum_cc / charge - mean_c * mean_c;
  const float covariance = sum_rc / charge - mean_r * mean_c;
  const float middle = 0.5f * (var_r + var_c), difference = 0.5f * (var_r - var_c);
  const float spread = sqrtf(difference * difference + covariance * covariance);
  const auto to_units = [](float variance) {
    const int32_t units = variance > 0.0f
        ? __float2int_rn(sqrtf(variance) / kClusterLengthUnit) : 0;
    return static_cast<uint8_t>(units > 255 ? 255 : units);
  };
  CountedCluster result;
  result.charge = charge;
  result.peak = static_cast<int16_t>(__float2int_rn(fminf(peak, 32767.0f)));
  result.size = static_cast<uint8_t>(size);
  result.hits = static_cast<uint8_t>(hits);
  result.length = to_units(middle + spread);
  result.width = to_units(middle - spread);
  result.flags = static_cast<uint8_t>((largest ? kClusterLargest : 0) | (open ? kClusterOpen : 0));
  result.unused = 0;
  return result;
}

template <typename InputT>
__device__ __forceinline__ HitNeighbourhood<InputT> counting_neighbourhood(
    const InputT* input, const uint32_t* mask, uint32_t frame_index, uint32_t height,
    uint32_t width, const CountingLimits& limits) {
  const uint32_t words_per_row = (width + 31) / 32;
  return HitNeighbourhood<InputT>{
      input + static_cast<uint64_t>(frame_index) * height * width,
      mask + static_cast<uint64_t>(frame_index) * height * words_per_row,
      static_cast<int32_t>(limits.excluded_edge_rows),
      static_cast<int32_t>(height - limits.excluded_edge_rows), static_cast<int32_t>(width), limits};
}

// Copies the hit mask without the hits the selection rejects, and counts what is left in every row.
template <typename InputT>
__global__ void stem_count_select_kernel(const InputT* input, uint32_t frames, uint32_t height,
                                         uint32_t width, CountingLimits limits, const uint32_t* mask,
                                         uint32_t* selected, uint32_t* row_counts) {
  const uint32_t words_per_row = (width + 31) / 32;
  const uint32_t total_words = frames * height * words_per_row;
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t word = blockIdx.x * blockDim.x + threadIdx.x; word < total_words; word += stride) {
    uint32_t bits = mask[word], kept = 0;
    if (bits != 0) {
      const uint32_t global_row = word / words_per_row;
      const uint32_t frame_index = global_row / height;
      const int32_t row = static_cast<int32_t>(global_row - frame_index * height);
      const int32_t first_column = static_cast<int32_t>((word - global_row * words_per_row) * 32);
      const HitNeighbourhood<InputT> near =
          counting_neighbourhood(input, mask, frame_index, height, width, limits);
      while (bits != 0) {
        const uint32_t lowest = bits & (~bits + 1u);
        const int32_t bit = __ffs(static_cast<int>(bits)) - 1;
        bits ^= lowest;
        const CountedCluster cluster = counting_cluster(near, row, first_column + bit);
        bool keep = (cluster.flags & kClusterLargest) != 0;
        if (limits.select == CountingSelection::kPristine) {
          keep = keep && cluster.hits == 1 && cluster.size <= limits.pristine_max_size &&
                 cluster.length <= limits.pristine_max_length;
        }
        if (keep) { kept |= lowest; }
      }
      if (kept != 0) {
        atomicAdd(&row_counts[global_row], static_cast<uint32_t>(__popc(kept)));
      }
    }
    selected[word] = kept;
  }
}

// What the file stores besides the position, for every hit of the list.
template <typename InputT>
__global__ void stem_count_describe_kernel(const InputT* input, uint32_t frames, uint32_t height,
                                           uint32_t width, CountingLimits limits,
                                           const uint32_t* mask, const uint32_t* row_offsets,
                                           CountingOutput output) {
  const uint32_t found = row_offsets[frames * height];
  const uint32_t stored = found < output.capacity ? found : output.capacity;
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t hit = blockIdx.x * blockDim.x + threadIdx.x; hit < stored; hit += stride) {
    // The last frame whose first event is not behind this one.
    uint32_t frame_index = 0, end = frames;
    while (end - frame_index > 1) {
      const uint32_t middle = (frame_index + end) / 2;
      if (row_offsets[middle * height] <= hit) { frame_index = middle; } else { end = middle; }
    }
    const int32_t row = static_cast<int32_t>(output.events[hit] / width);
    const int32_t column = static_cast<int32_t>(output.events[hit] % width);
    const HitNeighbourhood<InputT> near =
        counting_neighbourhood(input, mask, frame_index, height, width, limits);
    if (output.clusters != nullptr) { output.clusters[hit] = counting_cluster(near, row, column); }
    if (output.centroids != nullptr) {
      float charge = 0.0f, sum_r = 0.0f, sum_c = 0.0f;
      for (int32_t dr = -1; dr <= 1; ++dr) {
        for (int32_t dc = -1; dc <= 1; ++dc) {
          if (!near.inside(row + dr, column + dc)) { continue; }
          const float value = near.value(row + dr, column + dc);
          if (!(value > 0.0f) || value >= near.high(column + dc)) { continue; }
          charge += value;
          sum_r += value * static_cast<float>(dr);
          sum_c += value * static_cast<float>(dc);
        }
      }
      output.centroids[2ULL * hit] =
          static_cast<int8_t>(__float2int_rn(sum_r / charge / kCentroidUnit));
      output.centroids[2ULL * hit + 1] =
          static_cast<int8_t>(__float2int_rn(sum_c / charge / kCentroidUnit));
    }
    if (output.patches != nullptr) {
      const int32_t side = static_cast<int32_t>(output.patch), half = side / 2;
      int16_t* patch = output.patches + static_cast<uint64_t>(hit) * output.patch * output.patch;
      for (int32_t r = 0; r < side; ++r) {
        for (int32_t c = 0; c < side; ++c) {
          const int32_t image_row = row + r - half, image_column = column + c - half;
          patch[r * side + c] = near.inside(image_row, image_column)
              ? static_cast<int16_t>(__float2int_rn(
                    fmaxf(fminf(near.value(image_row, image_column), 32767.0f), -32767.0f)))
              : kPatchNoPixel;
        }
      }
    }
  }
}

template <typename InputT>
void launch_count_select(const InputT* input, uint32_t frames, uint32_t height, uint32_t width,
                         const CountingLimits& limits, const CountingScratch& scratch,
                         cudaStream_t stream) {
  const uint32_t threads = 256;
  const uint32_t blocks = counting_blocks(
      static_cast<uint64_t>(frames) * height * counting_words_per_row(width), threads);
  stem_count_select_kernel<InputT><<<blocks, threads, 0, stream>>>(
      input, frames, height, width, limits, scratch.mask, scratch.selected, scratch.row_counts);
  check_counting(cudaGetLastError(), "launch hit selection");
}

template <typename InputT>
void launch_count_describe(const InputT* input, uint32_t frames, uint32_t height, uint32_t width,
                           const CountingLimits& limits, const CountingScratch& scratch,
                           const CountingOutput& output, cudaStream_t stream) {
  // The number of hits is only known on the GPU: a fixed grid shares them out.
  const uint32_t threads = 256;
  const uint32_t blocks = std::min(counting_blocks(output.capacity, threads), 512u);
  stem_count_describe_kernel<InputT><<<blocks, threads, 0, stream>>>(
      input, frames, height, width, limits, scratch.mask, scratch.row_offsets, output);
  check_counting(cudaGetLastError(), "launch hit description");
}

__global__ void stem_count_emit_kernel(const uint32_t* mask, const uint32_t* row_offsets,
                                       uint32_t frames, uint32_t height, uint32_t width,
                                       uint32_t* events, uint32_t capacity) {
  const uint32_t words_per_row = (width + 31) / 32;
  const uint32_t rows = frames * height;
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t global_row = blockIdx.x * blockDim.x + threadIdx.x; global_row < rows;
       global_row += stride) {
    uint32_t position = row_offsets[global_row];
    const uint32_t end = row_offsets[global_row + 1];
    const uint32_t row_start = (global_row % height) * width;
    for (uint32_t word = 0; word < words_per_row && position < end; ++word) {
      uint32_t bits = mask[static_cast<uint64_t>(global_row) * words_per_row + word];
      while (bits != 0) {
        const uint32_t bit = static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
        bits &= bits - 1;
        if (position < capacity) { events[position] = row_start + word * 32 + bit; }
        ++position;
      }
    }
  }
}

void allocate_counting_scratch(CountingScratch& scratch, uint32_t max_frames, uint32_t height,
                               uint32_t width) {
  const uint64_t rows = static_cast<uint64_t>(max_frames) * height;
  const uint64_t words = rows * counting_words_per_row(width);
  // Row, word and event counters are 32 bit. 128 frames of 1024 x 3840 are 5e8 pixels.
  if (words * 32 > 0xffffffffULL) {
    throw std::runtime_error("electron counting: bucket has too many pixels for 32-bit indices");
  }
  check_counting(cudaMalloc(&scratch.mask, words * sizeof(uint32_t)), "allocate hit mask");
  check_counting(cudaMalloc(&scratch.selected, words * sizeof(uint32_t)), "allocate selection mask");
  check_counting(cudaMalloc(&scratch.row_counts, (rows + 1) * sizeof(uint32_t)),
                 "allocate row counts");
  check_counting(cudaMalloc(&scratch.row_offsets, (rows + 1) * sizeof(uint32_t)),
                 "allocate row offsets");
  check_counting(cub::DeviceScan::ExclusiveSum(nullptr, scratch.scan_temp_bytes, scratch.row_counts,
                                               scratch.row_offsets, static_cast<int>(rows + 1)),
                 "size prefix sum");
  if (scratch.scan_temp_bytes == 0) { scratch.scan_temp_bytes = 1; }
  check_counting(cudaMalloc(&scratch.scan_temp, scratch.scan_temp_bytes), "allocate prefix sum");
}

void free_counting_scratch(CountingScratch& scratch) {
  if (scratch.mask) { cudaFree(scratch.mask); }
  if (scratch.selected) { cudaFree(scratch.selected); }
  if (scratch.row_counts) { cudaFree(scratch.row_counts); }
  if (scratch.row_offsets) { cudaFree(scratch.row_offsets); }
  if (scratch.scan_temp) { cudaFree(scratch.scan_temp); }
  scratch = CountingScratch{};
}

void stem_count_electrons(const void* input, SampleType input_type, uint32_t frames,
                          uint32_t height, uint32_t width, const CountingLimits& limits,
                          const CountingScratch& scratch, const CountingOutput& output,
                          uint32_t* frame_offsets, cudaStream_t stream) {
  if (frames == 0) { return; }
  const uint32_t rows = frames * height;
  const uint32_t threads = 256;
  const uint32_t row_blocks = counting_blocks(rows, threads);

  const bool select = limits.select != CountingSelection::kAll;
  const uint32_t* const listed = select ? scratch.selected : scratch.mask;
  const auto clear_row_counts = [&] {
    check_counting(cudaMemsetAsync(scratch.row_counts, 0, (static_cast<size_t>(rows) + 1) *
                                   sizeof(uint32_t), stream), "clear row counts");
  };
  clear_row_counts();
  visit_samples(input, input_type, [&](const auto* samples) {
    launch_count_mask(samples, frames, height, width, limits, scratch, stream);
    if (select) {
      clear_row_counts();
      launch_count_select(samples, frames, height, width, limits, scratch, stream);
    }
  });
  // The scratch was sized for the largest bucket; a shorter one needs no more space.
  size_t temp_bytes = scratch.scan_temp_bytes;
  check_counting(cub::DeviceScan::ExclusiveSum(scratch.scan_temp, temp_bytes, scratch.row_counts,
                                               scratch.row_offsets, static_cast<int>(rows + 1),
                                               stream), "prefix sum");
  stem_count_emit_kernel<<<row_blocks, threads, 0, stream>>>(
      listed, scratch.row_offsets, frames, height, width, output.events, output.capacity);
  check_counting(cudaGetLastError(), "launch event output");
  if (output.clusters != nullptr || output.centroids != nullptr || output.patches != nullptr) {
    visit_samples(input, input_type, [&](const auto* samples) {
      launch_count_describe(samples, frames, height, width, limits, scratch, output, stream);
    });
  }
  // Every height-th row offset is the first event of a frame.
  check_counting(cudaMemcpy2DAsync(frame_offsets, sizeof(uint32_t), scratch.row_offsets,
                                   static_cast<size_t>(height) * sizeof(uint32_t),
                                   sizeof(uint32_t), static_cast<size_t>(frames) + 1,
                                   cudaMemcpyDeviceToHost, stream), "copy frame offsets");
}

}  // namespace stem
