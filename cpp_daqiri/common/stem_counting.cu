/* SPDX-License-Identifier: Apache-2.0
 *
 * Electron counting kernels (see stem_counting.h). Three steps on the GPU:
 *   1. one bit per pixel: is it a hit? plus the number of hits of every row;
 *   2. exclusive prefix sum of the row counts = where each row's hits go in the output list;
 *   3. write the hit pixels of every row at its offset.
 * The list comes out sorted without a sort, and the total is exact even if the output is too small.
 */
#include "stem_counting.h"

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

// Each thread handles 32 columns of one row and slides a 3 x 3 window along them, so a pixel is read
// about three times instead of nine.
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
      if (!limits.local_max) {
        for (int32_t column = first_column; column < end_column; ++column) {
          if (counting_value(frame, row, column, first_row, end_row, columns, limits) > 0.0f) {
            bits |= 1u << (column - first_column);
          }
        }
      } else {
        // above_below: larger of the pixels above and below; middle: the pixel itself.
        float left = -1.0f;  // largest of the three pixels one column to the left
        float middle = 0.0f, above_below = 0.0f;
        {
          const int32_t c = first_column - 1;
          const float a = counting_value(frame, row - 1, c, first_row, end_row, columns, limits);
          const float m = counting_value(frame, row, c, first_row, end_row, columns, limits);
          const float b = counting_value(frame, row + 1, c, first_row, end_row, columns, limits);
          left = fmaxf(fmaxf(a, b), m);
        }
        {
          const float a = counting_value(frame, row - 1, first_column, first_row, end_row, columns, limits);
          middle = counting_value(frame, row, first_column, first_row, end_row, columns, limits);
          const float b = counting_value(frame, row + 1, first_column, first_row, end_row, columns, limits);
          above_below = fmaxf(a, b);
        }
        for (int32_t column = first_column; column < end_column; ++column) {
          const int32_t c = column + 1;
          const float a = counting_value(frame, row - 1, c, first_row, end_row, columns, limits);
          const float m = counting_value(frame, row, c, first_row, end_row, columns, limits);
          const float b = counting_value(frame, row + 1, c, first_row, end_row, columns, limits);
          const float right = fmaxf(fmaxf(a, b), m);
          if (middle > 0.0f && middle > left && middle > right && middle > above_below) {
            bits |= 1u << (column - first_column);
          }
          left = fmaxf(above_below, middle);
          middle = m;
          above_below = fmaxf(a, b);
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
  if (scratch.row_counts) { cudaFree(scratch.row_counts); }
  if (scratch.row_offsets) { cudaFree(scratch.row_offsets); }
  if (scratch.scan_temp) { cudaFree(scratch.scan_temp); }
  scratch = CountingScratch{};
}

void stem_count_electrons(const void* input, SampleType input_type, uint32_t frames,
                          uint32_t height, uint32_t width, const CountingLimits& limits,
                          const CountingScratch& scratch, uint32_t* events, uint32_t capacity,
                          uint32_t* frame_offsets, cudaStream_t stream) {
  if (frames == 0) { return; }
  const uint32_t rows = frames * height;
  const uint32_t threads = 256;
  const uint32_t row_blocks = counting_blocks(rows, threads);

  check_counting(cudaMemsetAsync(scratch.row_counts, 0, (static_cast<size_t>(rows) + 1) *
                                 sizeof(uint32_t), stream), "clear row counts");
  visit_samples(input, input_type, [&](const auto* samples) {
    launch_count_mask(samples, frames, height, width, limits, scratch, stream);
  });
  // The scratch was sized for the largest bucket; a shorter one needs no more space.
  size_t temp_bytes = scratch.scan_temp_bytes;
  check_counting(cub::DeviceScan::ExclusiveSum(scratch.scan_temp, temp_bytes, scratch.row_counts,
                                               scratch.row_offsets, static_cast<int>(rows + 1),
                                               stream), "prefix sum");
  stem_count_emit_kernel<<<row_blocks, threads, 0, stream>>>(
      scratch.mask, scratch.row_offsets, frames, height, width, events, capacity);
  check_counting(cudaGetLastError(), "launch event output");
  // Every height-th row offset is the first event of a frame.
  check_counting(cudaMemcpy2DAsync(frame_offsets, sizeof(uint32_t), scratch.row_offsets,
                                   static_cast<size_t>(height) * sizeof(uint32_t),
                                   sizeof(uint32_t), static_cast<size_t>(frames) + 1,
                                   cudaMemcpyDeviceToHost, stream), "copy frame offsets");
}

}  // namespace stem
