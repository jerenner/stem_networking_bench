/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * CUDA kernels for the daqiri-based STEM pipeline. See stem_kernels.h for
 * the public surface and per-kernel TX/RX/processor roles.
 */

#include <cstring>
#include <stdexcept>
#include <string>

#include "stem_fpga_tiles.h"
#include "stem_kernels.h"
#include "stem_packet.h"

namespace stem {

namespace {

void check_cuda_launch(const char* kernel_name) {
  const cudaError_t err = cudaGetLastError();
  if (err == cudaSuccess) { return; }
  throw std::runtime_error(std::string(kernel_name) +
                           " launch failed: " + cudaGetErrorString(err));
}

}  // namespace

// ===========================================================================
// TX -- host-side STEM header stamp
// ===========================================================================
void stem_tx_stamp_packet(uint8_t* stem_header_dst, uint16_t row_number,
                          uint16_t source_id, uint64_t epoch_us) {
  std::memset(stem_header_dst, 0, STEM_HEADER_SIZE);
  // Bytes 4-5: row_number (little-endian on aarch64/x86; we write byte-wise
  // so the wire layout is portable).
  stem_header_dst[STEM_HDR_OFF_ROW_NUMBER_LO] =
      static_cast<uint8_t>(row_number & 0xff);
  stem_header_dst[STEM_HDR_OFF_ROW_NUMBER_HI] =
      static_cast<uint8_t>((row_number >> 8) & 0xff);
  stem_header_dst[STEM_HDR_OFF_SOURCE_ID_LO] =
      static_cast<uint8_t>(source_id & 0xff);
  stem_header_dst[STEM_HDR_OFF_SOURCE_ID_HI] =
      static_cast<uint8_t>((source_id >> 8) & 0xff);
  for (uint32_t i = 0; i < sizeof(uint64_t); ++i) {
    stem_header_dst[STEM_HDR_OFF_EPOCH_US + i] =
        static_cast<uint8_t>((epoch_us >> (i * 8)) & 0xff);
  }
}

// ===========================================================================
// TX -- in-place per-burst GPU header update.
//
// Each thread block handles one packet i in the burst. Writes the row_number
// and source_id bytes (and optionally epoch_us for packet 0). For
// pkt_idx > 0 the kernel ALSO zeroes the epoch_us slot, so the RX never
// sees a stale stamp left behind by a previous burst when DPDK rotates
// this buffer through position 0 -> ... -> position k. Without this the
// live latency p50/p99 would reflect mbuf pool rotation, not the real
// end-to-end latency.
// ===========================================================================
__global__ void stem_tx_update_burst_headers_kernel(
    uint8_t** gpu_bufs, const uint16_t* row_numbers, const uint16_t* source_ids,
    uint32_t pkts_in_burst, uint16_t header_offset,
    uint64_t epoch_us_for_first) {
  const uint32_t pkt_idx = blockIdx.x;
  if (pkt_idx >= pkts_in_burst) return;

  uint8_t* p = gpu_bufs[pkt_idx];
  if (p == nullptr) return;
  uint8_t* hdr = p + header_offset;

  if (threadIdx.x == 0) {
    const uint16_t rn = row_numbers[pkt_idx];
    const uint16_t sid = source_ids[pkt_idx];
    hdr[STEM_HDR_OFF_ROW_NUMBER_LO] = static_cast<uint8_t>(rn & 0xff);
    hdr[STEM_HDR_OFF_ROW_NUMBER_HI] = static_cast<uint8_t>((rn >> 8) & 0xff);
    hdr[STEM_HDR_OFF_SOURCE_ID_LO] = static_cast<uint8_t>(sid & 0xff);
    hdr[STEM_HDR_OFF_SOURCE_ID_HI] = static_cast<uint8_t>((sid >> 8) & 0xff);

    if (pkt_idx == 0) {
      if (epoch_us_for_first != 0) {
        for (uint32_t i = 0; i < sizeof(uint64_t); ++i) {
          hdr[STEM_HDR_OFF_EPOCH_US + i] =
              static_cast<uint8_t>((epoch_us_for_first >> (i * 8)) & 0xff);
        }
      }
    } else {
      // Zero epoch_us so a buffer that was once at position 0 doesn't
      // surface a stale stamp now that it has moved.
      for (uint32_t i = 0; i < sizeof(uint64_t); ++i) {
        hdr[STEM_HDR_OFF_EPOCH_US + i] = 0;
      }
    }
  }
}

void stem_tx_update_burst_headers(
    uint8_t** gpu_bufs, const uint16_t* row_numbers, const uint16_t* source_ids,
    uint32_t pkts_in_burst, uint16_t header_offset, uint64_t epoch_us_for_first,
    cudaStream_t stream) {
  if (pkts_in_burst == 0) { return; }
  stem_tx_update_burst_headers_kernel<<<pkts_in_burst, 32, 0, stream>>>(
      gpu_bufs, row_numbers, source_ids, pkts_in_burst, header_offset,
      epoch_us_for_first);
  check_cuda_launch("stem_tx_update_burst_headers_kernel");
}

// ===========================================================================
// RX -- shared device helper for STEM row layout.
//
// Layout (lifted verbatim from cpp/kernels.cu source_id_to_global_row):
//   - source IDs 0..3 fill rows 511..0 in interleaved groups of 4 ordered
//     as (3, 2, 1, 0) read top-to-bottom.
//   - source IDs 4..7 fill rows 512..1023 in interleaved groups of 4
//     ordered as (4, 5, 6, 7) read top-to-bottom.
// ===========================================================================
__device__ __forceinline__ int32_t
source_id_to_global_row(uint32_t source_id, uint32_t row_offset) {
  if (source_id < 4) {
    return 511 - static_cast<int32_t>(row_offset * 4 + source_id);
  }
  if (source_id < 8) {
    return 512 + static_cast<int32_t>(row_offset * 4 + (source_id - 4));
  }
  return -1;
}

// ===========================================================================
// RX -- header extraction
// ===========================================================================
__global__ void stem_extract_packet_headers_kernel(uint8_t** src_ptrs,
                                                   PacketHeaderInfo* headers,
                                                   uint32_t num_pkts,
                                                   bool fpga_tiles) {
  const uint32_t pkt_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (pkt_idx >= num_pkts) return;

  PacketHeaderInfo h{};
  h.source_id = 0xFFFF;
  h.global_row = -1;
  h.epoch_us = 0;

  uint8_t* src = src_ptrs[pkt_idx];
  if (src != nullptr && fpga_tiles) {
    const auto header = decode_fpga_tile_header(src);
    h.row_number = header.frame_number;
    h.frame_index = header.frame_number;
    h.source_id = header.tile_id;
    h.row_offset = header.tile_slot;
    h.global_row = header.valid ? 0 : -1;
  } else if (src != nullptr) {
    h.row_number =
        (static_cast<uint16_t>(src[5]) << 8) | static_cast<uint16_t>(src[4]);
    h.source_id =
        (static_cast<uint16_t>(src[7]) << 8) | static_cast<uint16_t>(src[6]);
    h.frame_index = h.row_number / ROWS_PER_SOURCE;
    h.row_offset = h.row_number % ROWS_PER_SOURCE;
    h.global_row = static_cast<int16_t>(
        source_id_to_global_row(h.source_id, h.row_offset));
    for (uint32_t i = 0; i < sizeof(uint64_t); ++i) {
      h.epoch_us |= static_cast<uint64_t>(src[STEM_HDR_OFF_EPOCH_US + i])
                    << (i * 8);
    }
  }
  headers[pkt_idx] = h;
}

void stem_extract_packet_headers(uint8_t** src_ptrs, PacketHeaderInfo* headers,
                                 uint32_t num_pkts, cudaStream_t stream,
                                 bool fpga_tiles) {
  if (num_pkts == 0) { return; }
  const uint32_t threads = 256;
  const uint32_t blocks = (num_pkts + threads - 1) / threads;
  stem_extract_packet_headers_kernel<<<blocks, threads, 0, stream>>>(
      src_ptrs, headers, num_pkts, fpga_tiles);
  check_cuda_launch("stem_extract_packet_headers_kernel");
}

// ===========================================================================
// RX -- tile-readout placement gather.
//
// Ported 1:1 from cpp/kernels.cu::tile_geometry +
// gather_tile_packets_by_placement (upstream jerenner/stem_networking_bench
// `tiling` branch). This is the only RX gather path; the legacy row-based
// path was removed because LBNL's FPGA cannot emit row-shaped payloads.
//
// When the daqiri test TX still emits 7680 B row payloads, the kernel
// optionally fills the missing 256 samples of a 4096-sample tile by
// wrapping back to the start of the available payload.
// ===========================================================================
__device__ __forceinline__ bool tile_geometry(uint32_t tile_index,
                                              uint32_t& row_start,
                                              uint32_t& col_start,
                                              uint32_t& tile_height,
                                              uint32_t& tile_width) {
  constexpr uint32_t kZlpTileCols = TILE_ZLP_COLUMNS / TILE_ZLP_TILE_WIDTH;
  constexpr uint32_t kZlpTileRows = FRAME_HEIGHT / TILE_ZLP_TILE_HEIGHT;
  constexpr uint32_t kZlpTiles = kZlpTileCols * kZlpTileRows;
  constexpr uint32_t kCoreColumns = FRAME_WIDTH - TILE_ZLP_COLUMNS;
  constexpr uint32_t kCoreTileCols = kCoreColumns / TILE_CORE_TILE_WIDTH;
  constexpr uint32_t kCoreTileRows = FRAME_HEIGHT / TILE_CORE_TILE_HEIGHT;
  constexpr uint32_t kCoreTiles = kCoreTileCols * kCoreTileRows;

  if (tile_index < kZlpTiles) {
    const uint32_t tile_row = tile_index / kZlpTileCols;
    const uint32_t tile_col = tile_index % kZlpTileCols;
    row_start = tile_row * TILE_ZLP_TILE_HEIGHT;
    col_start = tile_col * TILE_ZLP_TILE_WIDTH;
    tile_height = TILE_ZLP_TILE_HEIGHT;
    tile_width = TILE_ZLP_TILE_WIDTH;
    return true;
  }

  const uint32_t core_index = tile_index - kZlpTiles;
  if (core_index >= kCoreTiles) { return false; }

  const uint32_t tile_row = core_index / kCoreTileCols;
  const uint32_t tile_col = core_index % kCoreTileCols;
  row_start = tile_row * TILE_CORE_TILE_HEIGHT;
  col_start = TILE_ZLP_COLUMNS + tile_col * TILE_CORE_TILE_WIDTH;
  tile_height = TILE_CORE_TILE_HEIGHT;
  tile_width = TILE_CORE_TILE_WIDTH;
  return true;
}

template <bool DecodeSigned12, bool OrientRows = false>
__global__ void stem_gather_tile_packets_by_placement_kernel(
    uint8_t** src_ptrs, const PacketPlacement* placements, uint8_t* dst_base,
    uint16_t available_payload_len, uint16_t header_len, uint32_t num_pkts,
    uint32_t frames, uint32_t frame_height, uint32_t frame_width,
    bool duplicate_prefix_to_simulate_tile_payload,
    FrameRowFlips row_flips, const uint16_t* remap_col = nullptr,
    const uint8_t* remap_vflip = nullptr) {
  const uint32_t pkt_idx = blockIdx.x;
  if (pkt_idx >= num_pkts) { return; }

  const PacketPlacement placement = placements[pkt_idx];
  if (!placement.valid || placement.relative_frame >= frames) { return; }

  uint32_t row_start = 0;
  uint32_t col_start = 0;
  uint32_t tile_h = 0;
  uint32_t tile_w = 0;
  if (!tile_geometry(placement.tile_index, row_start, col_start, tile_h,
                     tile_w)) {
    return;
  }
  if (row_start + tile_h > frame_height || col_start + tile_w > frame_width) {
    return;
  }

  uint8_t* src = src_ptrs[pkt_idx];
  if (src == nullptr) { return; }

  const uint16_t* payload = reinterpret_cast<const uint16_t*>(src + header_len);
  uint16_t* output = reinterpret_cast<uint16_t*>(dst_base);
  const uint32_t available_samples = available_payload_len / sizeof(uint16_t);
  const uint64_t frame_offset =
      static_cast<uint64_t>(placement.relative_frame) *
      static_cast<uint64_t>(frame_height) * static_cast<uint64_t>(frame_width);

  for (uint32_t sample_idx = threadIdx.x; sample_idx < TILE_SAMPLES;
       sample_idx += blockDim.x) {
    uint32_t src_sample_idx = sample_idx;
    if (duplicate_prefix_to_simulate_tile_payload &&
        src_sample_idx >= available_samples) {
      src_sample_idx -= available_samples;
    }
    if (src_sample_idx >= available_samples) { continue; }

    const uint32_t local_row = sample_idx / tile_w;
    const uint32_t local_col = sample_idx - local_row * tile_w;
    if (local_row >= tile_h) { continue; }

    uint32_t destination_row = row_start + local_row;
    if constexpr (OrientRows) {
      destination_row = orient_detector_row(destination_row, row_flips);
    }
    // Optional sensor remap (first operation after the tile gather, as if the
    // FPGA did it): native column -> sensor column through a lookup table, and
    // a full vertical flip (row -> 1023 - row) of the columns flagged in
    // remap_vflip (indexed by the DESTINATION column). Same order as the GUI's
    // apply_column_map: column permutation, then V flips.
    uint32_t destination_col = col_start + local_col;
    if (remap_col != nullptr) {
      destination_col = remap_col[destination_col];
      if (remap_vflip[destination_col] != 0) {
        destination_row = frame_height - 1 - destination_row;
      }
    }
    const uint64_t dst_idx = frame_offset +
                             static_cast<uint64_t>(destination_row) *
                                 static_cast<uint64_t>(frame_width) +
                             static_cast<uint64_t>(destination_col);
    if constexpr (DecodeSigned12) {
      reinterpret_cast<int16_t*>(dst_base)[dst_idx] =
          decode_twos_complement_12(payload[src_sample_idx]);
    } else {
      output[dst_idx] = payload[src_sample_idx];
    }
  }
}

template <bool DecodeSigned12>
void launch_stem_gather_tile_packets(
    uint8_t** src_ptrs, const PacketPlacement* placements, uint8_t* dst_base,
    uint16_t available_payload_len, uint16_t header_len, uint32_t num_pkts,
    uint32_t frames, uint32_t frame_height, uint32_t frame_width,
    bool duplicate_prefix_to_simulate_tile_payload, cudaStream_t stream,
    FrameRowFlips row_flips, const uint16_t* remap_col,
    const uint8_t* remap_vflip) {
  if (row_flips.enabled() || remap_col != nullptr) {
    stem_gather_tile_packets_by_placement_kernel<DecodeSigned12, true>
        <<<num_pkts, 256, 0, stream>>>(
            src_ptrs, placements, dst_base, available_payload_len, header_len,
            num_pkts, frames, frame_height, frame_width,
            duplicate_prefix_to_simulate_tile_payload, row_flips, remap_col,
            remap_vflip);
  } else {
    stem_gather_tile_packets_by_placement_kernel<DecodeSigned12, false>
        <<<num_pkts, 256, 0, stream>>>(
            src_ptrs, placements, dst_base, available_payload_len, header_len,
            num_pkts, frames, frame_height, frame_width,
            duplicate_prefix_to_simulate_tile_payload, row_flips, remap_col,
            remap_vflip);
  }
}

void stem_gather_tile_packets_by_placement(
    uint8_t** src_ptrs, const PacketPlacement* placements, uint8_t* dst_base,
    uint16_t available_payload_len, uint16_t header_len, uint32_t num_pkts,
    uint32_t frames, uint32_t frame_height, uint32_t frame_width,
    bool duplicate_prefix_to_simulate_tile_payload, cudaStream_t stream,
    SampleEncoding sample_encoding, FrameRowFlips row_flips,
    const uint16_t* remap_col, const uint8_t* remap_vflip) {
  if (num_pkts == 0) { return; }
  if (remap_col != nullptr &&
      (remap_vflip == nullptr || frame_height != FRAME_HEIGHT ||
       frame_width != FRAME_WIDTH)) {
    throw std::runtime_error(
        "sensor remap requires remap tables and 1024x3840 frames");
  }
  if (row_flips.enabled() && frame_height != FRAME_HEIGHT) {
    throw std::runtime_error("detector row flips require 1024-row frames");
  }
  if (row_flips.flip_bottom_reference_rows &&
      row_flips.layout_version != DETECTOR_ROW_LAYOUT_VERSION) {
    throw std::runtime_error("tile gather requires the current detector row layout");
  }
  if (sample_encoding == SampleEncoding::kTwosComplement12) {
    launch_stem_gather_tile_packets<true>(
        src_ptrs, placements, dst_base, available_payload_len, header_len,
        num_pkts, frames, frame_height, frame_width,
        duplicate_prefix_to_simulate_tile_payload, stream, row_flips, remap_col,
        remap_vflip);
  } else {
    launch_stem_gather_tile_packets<false>(
        src_ptrs, placements, dst_base, available_payload_len, header_len,
        num_pkts, frames, frame_height, frame_width,
        duplicate_prefix_to_simulate_tile_payload, stream, row_flips, remap_col,
        remap_vflip);
  }
  check_cuda_launch("stem_gather_tile_packets_by_placement_kernel");
}

// ===========================================================================
// Processor -- fused dark subtraction, BLR correction, and batch mean
// ===========================================================================
template <typename InputT>
__global__ void stem_compute_blr_baseline_kernel(
    const InputT* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, uint32_t zlp_bins,
    uint32_t bins_per_half, bool subtract_dark) {
  const uint64_t baseline_values =
      static_cast<uint64_t>(frames) * 2 * bins_per_half;
  const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;

  for (uint64_t baseline_idx =
           static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       baseline_idx < baseline_values; baseline_idx += stride) {
    const uint32_t bin = baseline_idx % bins_per_half;
    const uint64_t frame_half = baseline_idx / bins_per_half;
    const uint32_t half = frame_half % 2;
    const uint32_t frame = frame_half / 2;
    const bool is_zlp = bin < zlp_bins;
    const uint32_t group_columns =
        is_zlp ? zlp_group_columns : core_group_columns;
    const uint32_t group_start =
        is_zlp ? bin * zlp_group_columns
               : zlp_width + (bin - zlp_bins) * core_group_columns;
    // The detector sends pattern row, meta row, then the 30 BLR rows at the detector EDGE of each half (top half: rows
    // 0 / 1 / 2..31; bottom half in layout v2: rows 1023 / 1022 / 992..1021). The pattern and meta rows must NOT enter the
    // baseline (they never cancel against the dark): skip blr_edge_skip rows at the edge, then average blr_rows rows.
    const uint32_t row_start =
        half == 0 ? blr_edge_skip : height - blr_edge_skip - blr_rows;

    float sum = 0.0f;
    for (uint32_t row_offset = 0; row_offset < blr_rows; ++row_offset) {
      const uint64_t pixel_base =
          static_cast<uint64_t>(row_start + row_offset) * width + group_start;
      const uint64_t input_base =
          static_cast<uint64_t>(frame) * frame_pixels + pixel_base;
      for (uint32_t col_offset = 0; col_offset < group_columns; ++col_offset) {
        const uint64_t pixel_idx = pixel_base + col_offset;
        const float dark_value = subtract_dark ? dark_frame[pixel_idx] : 0.0f;
        sum += static_cast<float>(input[input_base + col_offset]) - dark_value;
      }
    }
    baseline[baseline_idx] =
        sum / static_cast<float>(blr_rows * group_columns);
  }
}

template <typename InputT>
void launch_stem_compute_blr_baseline(
    const InputT* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream) {
  if (frames == 0 || height == 0 || width == 0 || blr_rows == 0) { return; }

  const uint32_t zlp_bins = zlp_width / zlp_group_columns;
  const uint32_t core_bins = (width - zlp_width) / core_group_columns;
  const uint32_t bins_per_half = zlp_bins + core_bins;
  const uint64_t baseline_values =
      static_cast<uint64_t>(frames) * 2 * bins_per_half;
  const uint32_t threads = 256;
  const uint64_t required_blocks = (baseline_values + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);

  stem_compute_blr_baseline_kernel<InputT><<<blocks, threads, 0, stream>>>(
      input, dark_frame, baseline, frames, height, width, blr_rows,
      blr_edge_skip, zlp_width, zlp_group_columns, core_group_columns,
      zlp_bins, bins_per_half, subtract_dark);
  check_cuda_launch("stem_compute_blr_baseline_kernel");
}

void stem_compute_blr_baseline(
    const uint16_t* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream) {
  launch_stem_compute_blr_baseline(
      input, dark_frame, baseline, frames, height, width, blr_rows,
      blr_edge_skip, zlp_width, zlp_group_columns, core_group_columns,
      subtract_dark, stream);
}

void stem_compute_blr_baseline(
    const int16_t* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream) {
  launch_stem_compute_blr_baseline(
      input, dark_frame, baseline, frames, height, width, blr_rows,
      blr_edge_skip, zlp_width, zlp_group_columns, core_group_columns,
      subtract_dark, stream);
}

void stem_compute_blr_baseline(
    const float* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream) {
  launch_stem_compute_blr_baseline(
      input, dark_frame, baseline, frames, height, width, blr_rows,
      blr_edge_skip, zlp_width, zlp_group_columns, core_group_columns,
      subtract_dark, stream);
}

template <typename InputT>
__global__ void stem_correct_with_blr_and_mean_kernel(
    const InputT* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, uint32_t zlp_bins,
    uint32_t bins_per_half, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean) {
  const uint32_t frame_pixels = height * width;
  const uint32_t pixel_stride = blockDim.x * gridDim.x;
  const uint32_t half_height = height / 2;

  for (uint32_t pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
       pixel_idx < frame_pixels; pixel_idx += pixel_stride) {
    const uint32_t row = pixel_idx / width;
    const uint32_t col = pixel_idx - row * width;
    const uint32_t half = row < half_height ? 0 : 1;
    uint32_t bin = 0;
    if (apply_blr) {
      bin = col < zlp_width
                ? col / zlp_group_columns
                : zlp_bins + (col - zlp_width) / core_group_columns;
    }
    const float dark_value = subtract_dark ? dark_frame[pixel_idx] : 0.0f;

    float sum = 0.0f;
    for (uint32_t frame = 0; frame < frames; ++frame) {
      const uint64_t idx =
          static_cast<uint64_t>(frame) * frame_pixels + pixel_idx;
      float value = static_cast<float>(input[idx]) - dark_value;
      if (apply_blr) {
        const uint64_t baseline_idx =
            (static_cast<uint64_t>(frame) * 2 + half) * bins_per_half + bin;
        value -= blr_baseline[baseline_idx];
      }
      output[idx] = value;
      if (compute_batch_mean) { sum += value; }
    }
    if (compute_batch_mean) {
      batch_mean[pixel_idx] = sum / static_cast<float>(frames);
    }
  }
}

template <typename InputT>
void launch_stem_correct_with_blr_and_mean(
    const InputT* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream) {
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;
  const uint64_t total_values = static_cast<uint64_t>(frames) * frame_pixels;
  if (total_values == 0) { return; }

  const uint32_t zlp_bins = apply_blr ? zlp_width / zlp_group_columns : 0;
  const uint32_t core_bins =
      apply_blr ? (width - zlp_width) / core_group_columns : 0;
  const uint32_t bins_per_half = zlp_bins + core_bins;
  const uint32_t threads = 256;
  const uint64_t required_blocks = (frame_pixels + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);

  stem_correct_with_blr_and_mean_kernel<InputT><<<blocks, threads, 0, stream>>>(
      input, dark_frame, blr_baseline, output, batch_mean, frames, height,
      width, zlp_width, zlp_group_columns, core_group_columns, zlp_bins,
      bins_per_half, subtract_dark, apply_blr, compute_batch_mean);
  check_cuda_launch("stem_correct_with_blr_and_mean_kernel");
}

void stem_correct_with_blr_and_mean(
    const uint16_t* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream) {
  launch_stem_correct_with_blr_and_mean(
      input, dark_frame, blr_baseline, output, batch_mean, frames, height,
      width, zlp_width, zlp_group_columns, core_group_columns, subtract_dark,
      apply_blr, compute_batch_mean, stream);
}

void stem_correct_with_blr_and_mean(
    const int16_t* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream) {
  launch_stem_correct_with_blr_and_mean(
      input, dark_frame, blr_baseline, output, batch_mean, frames, height,
      width, zlp_width, zlp_group_columns, core_group_columns, subtract_dark,
      apply_blr, compute_batch_mean, stream);
}

void stem_correct_with_blr_and_mean(
    const float* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream) {
  launch_stem_correct_with_blr_and_mean(
      input, dark_frame, blr_baseline, output, batch_mean, frames, height,
      width, zlp_width, zlp_group_columns, core_group_columns, subtract_dark,
      apply_blr, compute_batch_mean, stream);
}

__device__ __forceinline__ float stem_median_from_small_window(float* values,
                                                               uint32_t count) {
  const uint32_t median_idx = count / 2;
  for (uint32_t i = 0; i <= median_idx; ++i) {
    uint32_t min_idx = i;
    float min_value = values[i];
    for (uint32_t j = i + 1; j < count; ++j) {
      if (values[j] < min_value) {
        min_value = values[j];
        min_idx = j;
      }
    }
    values[min_idx] = values[i];
    values[i] = min_value;
  }
  return values[median_idx];
}

__global__ void stem_apply_dynamic_and_valid_pixel_mask_float_kernel(
    float* input, const float* batch_mean, const float* valid_pixel_mask,
    uint32_t frames, uint32_t height, uint32_t width,
    uint32_t median_window_pixels, float threshold_ratio,
    float threshold_offset, uint32_t excluded_edge_rows,
    bool apply_dynamic_mask, bool two_sided, bool apply_valid_pixel_mask) {
  constexpr uint32_t kMaxMedianWindowPixels = 129;
  float window_values[kMaxMedianWindowPixels];

  const uint32_t frame_pixels = height * width;
  const uint32_t pixel_stride = blockDim.x * gridDim.x;
  const uint32_t half_height = height / 2;

  for (uint32_t pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
       pixel_idx < frame_pixels; pixel_idx += pixel_stride) {
    const uint32_t row = pixel_idx / width;
    const uint32_t col = pixel_idx - row * width;
    bool should_zero =
        apply_valid_pixel_mask && valid_pixel_mask[pixel_idx] == 0.0f;

    if (apply_dynamic_mask && !should_zero) {
      const bool top_half = row < half_height;
      const uint32_t half_start = top_half ? excluded_edge_rows : half_height;
      const uint32_t half_end =
          top_half ? half_height : height - excluded_edge_rows;
      if (row >= half_start && row < half_end) {
        const uint32_t radius = median_window_pixels / 2;
        uint32_t row_start = row > radius ? row - radius : half_start;
        row_start = row_start < half_start ? half_start : row_start;
        uint32_t row_end = row + radius + 1;
        row_end = row_end > half_end ? half_end : row_end;

        uint32_t count = 0;
        for (uint32_t sample_row = row_start;
             sample_row < row_end && count < kMaxMedianWindowPixels;
             ++sample_row) {
          window_values[count++] =
              batch_mean[static_cast<uint64_t>(sample_row) * width + col];
        }
        if (count > 0) {
          const float local_median =
              stem_median_from_small_window(window_values, count);
          const float current_value = batch_mean[pixel_idx];
          const float reference = local_median * threshold_ratio;
          const float deviation = current_value - reference;
          should_zero = two_sided ? fabsf(deviation) > threshold_offset
                                  : deviation > threshold_offset;
        }
      }
    }
    if (!should_zero) { continue; }

    for (uint32_t frame = 0; frame < frames; ++frame) {
      const uint64_t idx =
          static_cast<uint64_t>(frame) * frame_pixels + pixel_idx;
      input[idx] = 0.0f;
    }
  }
}

void stem_apply_dynamic_and_valid_pixel_mask_float(
    float* input, const float* batch_mean, const float* valid_pixel_mask,
    uint32_t frames, uint32_t height, uint32_t width,
    uint32_t median_window_pixels, float threshold_ratio,
    float threshold_offset, uint32_t excluded_edge_rows,
    bool apply_dynamic_mask, bool two_sided, bool apply_valid_pixel_mask,
    cudaStream_t stream) {
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;
  const uint64_t total_values = static_cast<uint64_t>(frames) * frame_pixels;
  if (total_values == 0 || (!apply_dynamic_mask && !apply_valid_pixel_mask)) {
    return;
  }

  const uint32_t threads = 256;
  const uint64_t required_blocks = (frame_pixels + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);

  stem_apply_dynamic_and_valid_pixel_mask_float_kernel<<<blocks, threads, 0,
                                                         stream>>>(
      input, batch_mean, valid_pixel_mask, frames, height, width,
      median_window_pixels, threshold_ratio, threshold_offset,
      excluded_edge_rows, apply_dynamic_mask, two_sided,
      apply_valid_pixel_mask);
  check_cuda_launch("stem_apply_dynamic_and_valid_pixel_mask_float_kernel");
}

__global__ void stem_apply_valid_pixel_mask_float_kernel(
    float* input, const float* valid_pixel_mask, uint32_t frames,
    uint32_t frame_pixels) {
  const uint32_t pixel_stride = blockDim.x * gridDim.x;
  for (uint32_t pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
       pixel_idx < frame_pixels; pixel_idx += pixel_stride) {
    if (valid_pixel_mask[pixel_idx] != 0.0f) { continue; }
    for (uint32_t frame = 0; frame < frames; ++frame) {
      const uint64_t idx =
          static_cast<uint64_t>(frame) * frame_pixels + pixel_idx;
      input[idx] = 0.0f;
    }
  }
}

void stem_apply_valid_pixel_mask_float(
    float* input, const float* valid_pixel_mask, uint32_t frames,
    uint32_t height, uint32_t width, cudaStream_t stream) {
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;
  const uint64_t total_values = static_cast<uint64_t>(frames) * frame_pixels;
  if (total_values == 0) { return; }
  const uint32_t threads = 256;
  const uint64_t required_blocks = (frame_pixels + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);
  stem_apply_valid_pixel_mask_float_kernel<<<blocks, threads, 0, stream>>>(
      input, valid_pixel_mask, frames, static_cast<uint32_t>(frame_pixels));
  check_cuda_launch("stem_apply_valid_pixel_mask_float_kernel");
}

__global__ void stem_sum_frames_float_to_frame_kernel(const float* input,
                                                      float* output,
                                                      uint32_t frames,
                                                      uint32_t frame_pixels) {
  const uint32_t pixel_stride = blockDim.x * gridDim.x;

  for (uint32_t pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
       pixel_idx < frame_pixels; pixel_idx += pixel_stride) {
    float sum = 0.0f;
    for (uint32_t frame = 0; frame < frames; ++frame) {
      const uint64_t idx =
          static_cast<uint64_t>(frame) * frame_pixels + pixel_idx;
      sum += input[idx];
    }
    output[pixel_idx] = sum;
  }
}

void stem_sum_frames_float_to_frame(const float* input, float* output,
                                    uint32_t frames, uint32_t height,
                                    uint32_t width, cudaStream_t stream) {
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;
  const uint64_t total_values = static_cast<uint64_t>(frames) * frame_pixels;
  if (total_values == 0) { return; }

  const uint32_t threads = 256;
  const uint64_t required_blocks = (frame_pixels + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);

  stem_sum_frames_float_to_frame_kernel<<<blocks, threads, 0, stream>>>(
      input, output, frames, static_cast<uint32_t>(frame_pixels));
  check_cuda_launch("stem_sum_frames_float_to_frame_kernel");
}

__global__ void stem_threshold_frames_float_kernel(
    const float* input, float* output, uint32_t total_values,
    uint32_t frame_pixels, uint32_t width, uint32_t zlp_width,
    float zlp_threshold, float core_threshold) {
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < total_values; index += stride) {
    const uint32_t pixel_idx = index % frame_pixels;
    const uint32_t col = pixel_idx % width;
    const float threshold = col < zlp_width ? zlp_threshold : core_threshold;
    const float value = input[index];
    output[index] = value > threshold ? value : 0.0f;
  }
}

void stem_threshold_frames_float(const float* input, float* output,
                                 uint32_t frames, uint32_t height,
                                 uint32_t width, uint32_t zlp_width,
                                 float zlp_threshold, float core_threshold,
                                 cudaStream_t stream) {
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;
  const uint64_t total_values = static_cast<uint64_t>(frames) * frame_pixels;
  if (total_values == 0) { return; }
  const uint32_t threads = 256;
  const uint64_t required_blocks = (total_values + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);
  stem_threshold_frames_float_kernel<<<blocks, threads, 0, stream>>>(
      input, output, static_cast<uint32_t>(total_values),
      static_cast<uint32_t>(frame_pixels), width, zlp_width, zlp_threshold,
      core_threshold);
  check_cuda_launch("stem_threshold_frames_float_kernel");
}

template <typename InputT>
__global__ void stem_extract_representative_and_sum_kernel(
    const InputT* input, const float* dark_frame, float* representative,
    float* sum_output, uint32_t frames, uint32_t frame_pixels, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, double* accumulator, float* cumulative,
    const uint32_t* zero_bits) {
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t pixel_idx = blockIdx.x * blockDim.x + threadIdx.x;
       pixel_idx < frame_pixels; pixel_idx += stride) {
    const uint32_t col = pixel_idx % width;
    const float dark_value = subtract_dark ? dark_frame[pixel_idx] : 0.0f;
    const float threshold = col < zlp_width ? zlp_threshold : core_threshold;
    float sum = 0.0f;
    float representative_value = 0.0f;
    for (uint32_t frame = 0; frame < frames; ++frame) {
      const uint64_t index =
          static_cast<uint64_t>(frame) * frame_pixels + pixel_idx;
      float value = static_cast<float>(input[index]) - dark_value;
      if (zero_bits != nullptr && ((zero_bits[index >> 5] >> (index & 31)) & 1u)) {
        value = 0.0f;  // sample the bad-pixel filter replaced: 0 after the dark subtraction
      }
      if (apply_threshold && value <= threshold) { value = 0.0f; }
      if (frame == representative_frame_index) {
        representative_value = value;
      }
      sum += value;
    }
    if (representative != nullptr) {
      representative[pixel_idx] = representative_value;
    }
    if (sum_output != nullptr) { sum_output[pixel_idx] = sum; }
    if (accumulator != nullptr) {
      // Each thread owns its pixel and one stream launches this kernel per
      // receiver, so the read-modify-write is race free.
      const double total = accumulator[pixel_idx] + static_cast<double>(sum);
      accumulator[pixel_idx] = total;
      if (cumulative != nullptr) {
        cumulative[pixel_idx] = static_cast<float>(total);
      }
    }
  }
}

template <typename InputT>
void launch_stem_extract_representative_and_sum(
    const InputT* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream, double* accumulator,
    float* cumulative, const uint32_t* zero_bits) {
  const uint64_t frame_pixels = static_cast<uint64_t>(height) * width;
  if (frames == 0 || frame_pixels == 0) { return; }
  const uint32_t threads = 256;
  const uint64_t required_blocks = (frame_pixels + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);
  const uint32_t selected_frame =
      representative_frame_index < frames ? representative_frame_index
                                          : frames - 1;
  stem_extract_representative_and_sum_kernel<InputT>
      <<<blocks, threads, 0, stream>>>(
          input, dark_frame, representative, sum, frames,
          static_cast<uint32_t>(frame_pixels), width, selected_frame,
          subtract_dark, apply_threshold, zlp_width, zlp_threshold,
          core_threshold, accumulator, cumulative, zero_bits);
  check_cuda_launch("stem_extract_representative_and_sum_kernel");
}

void stem_extract_representative_and_sum(
    const uint16_t* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream, double* accumulator,
    float* cumulative, const uint32_t* zero_bits) {
  launch_stem_extract_representative_and_sum(
      input, dark_frame, representative, sum, frames, height, width,
      representative_frame_index, subtract_dark, apply_threshold, zlp_width,
      zlp_threshold, core_threshold, stream, accumulator, cumulative, zero_bits);
}

void stem_extract_representative_and_sum(
    const int16_t* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream, double* accumulator,
    float* cumulative, const uint32_t* zero_bits) {
  launch_stem_extract_representative_and_sum(
      input, dark_frame, representative, sum, frames, height, width,
      representative_frame_index, subtract_dark, apply_threshold, zlp_width,
      zlp_threshold, core_threshold, stream, accumulator, cumulative, zero_bits);
}

void stem_extract_representative_and_sum(
    const float* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream, double* accumulator,
    float* cumulative, const uint32_t* zero_bits) {
  launch_stem_extract_representative_and_sum(
      input, dark_frame, representative, sum, frames, height, width,
      representative_frame_index, subtract_dark, apply_threshold, zlp_width,
      zlp_threshold, core_threshold, stream, accumulator, cumulative, zero_bits);
}


// ---------------------------------------------------------------------------
// Bad-pixel filter (see stem_kernels.h). One thread per pixel of the rows of
// this phase (row % 3 == phase); the candidate mask is tested once per pixel,
// then the thread walks the frames of the bucket.
// ---------------------------------------------------------------------------
__global__ void stem_bad_pixel_filter_int16_kernel(
    int16_t* data, const uint8_t* candidates, uint32_t frames,
    uint32_t height, uint32_t width, uint32_t phase, uint32_t threshold,
    uint32_t radius, uint32_t excluded_edge_rows, uint32_t pattern_mask,
    uint32_t pattern_value, unsigned long long* replaced,
    bool filter_reference_rows, uint32_t* flag_bits) {
  const uint32_t rows_in_phase = height > phase ? (height - phase + 2) / 3 : 0;
  const uint32_t phase_pixels = rows_in_phase * width;
  const uint32_t frame_pixels = height * width;
  const uint32_t half_height = height / 2;
  const uint32_t stride = blockDim.x * gridDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < phase_pixels;
       i += stride) {
    const uint32_t row = phase + 3 * (i / width);
    const uint32_t col = i % width;
    const uint32_t pixel = row * width + col;
    if (candidates[pixel] == 0) { continue; }
    // Region of this row: the imaging rows of its half, or (filter_reference_rows) the reference block it belongs to.
    uint32_t half_start, half_end;
    if (row < excluded_edge_rows) {
      if (!filter_reference_rows) { continue; }
      half_start = 0; half_end = excluded_edge_rows;
    } else if (row < half_height) {
      half_start = excluded_edge_rows; half_end = half_height;
    } else if (row < height - excluded_edge_rows) {
      half_start = half_height; half_end = height - excluded_edge_rows;
    } else {
      if (!filter_reference_rows) { continue; }
      half_start = height - excluded_edge_rows; half_end = height;
    }
    for (uint32_t frame = 0; frame < frames; ++frame) {
      int16_t* image = data + static_cast<uint64_t>(frame) * frame_pixels;
      const int value = image[pixel];
      if ((static_cast<uint32_t>(value) & 0xFFFFu & pattern_mask) !=
          pattern_value) {
        continue;
      }
      int neighbours[8];
      int count = 0;
      for (uint32_t d = 1; d <= radius; ++d) {
        if (row >= half_start + d) {
          const int n = image[(row - d) * width + col];
          if (n != 0) { neighbours[count++] = n; }
        }
        if (row + d < half_end) {
          const int n = image[(row + d) * width + col];
          if (n != 0) { neighbours[count++] = n; }
        }
      }
      if (count == 0) { continue; }
      for (int a = 1; a < count; ++a) {  // insertion sort, count <= 8
        const int key = neighbours[a];
        int b = a - 1;
        while (b >= 0 && neighbours[b] > key) {
          neighbours[b + 1] = neighbours[b];
          --b;
        }
        neighbours[b + 1] = key;
      }
      const int median =
          (count & 1) ? neighbours[count / 2]
                      : (neighbours[count / 2 - 1] + neighbours[count / 2]) >> 1;
      const int deviation = value - median;
      if ((deviation < 0 ? -deviation : deviation) <= static_cast<int>(threshold)) {
        continue;
      }
      image[pixel] = static_cast<int16_t>(median);
      if (flag_bits != nullptr) {
        const uint64_t bit = static_cast<uint64_t>(frame) * frame_pixels + pixel;
        atomicOr(&flag_bits[bit >> 5], 1u << (bit & 31));
      }
      if (replaced != nullptr) { atomicAdd(replaced, 1ULL); }
    }
  }
}

void stem_bad_pixel_filter_int16(int16_t* data, const uint8_t* candidates,
                                 uint32_t frames, uint32_t height,
                                 uint32_t width, uint32_t threshold,
                                 uint32_t radius, uint32_t excluded_edge_rows,
                                 uint32_t pattern_mask, uint32_t pattern_value,
                                 unsigned long long* replaced,
                                 bool filter_reference_rows,
                                 uint32_t* flag_bits, cudaStream_t stream) {
  if (frames == 0 || height == 0 || width == 0 || radius == 0 || radius > 4 ||
      data == nullptr || candidates == nullptr) {
    return;
  }
  const uint32_t threads = 256;
  for (uint32_t phase = 0; phase < 3; ++phase) {
    const uint32_t rows_in_phase = height > phase ? (height - phase + 2) / 3 : 0;
    const uint64_t phase_pixels = static_cast<uint64_t>(rows_in_phase) * width;
    if (phase_pixels == 0) { continue; }
    const uint64_t required_blocks = (phase_pixels + threads - 1) / threads;
    const uint32_t blocks = static_cast<uint32_t>(
        required_blocks > 65535ULL ? 65535ULL : required_blocks);
    stem_bad_pixel_filter_int16_kernel<<<blocks, threads, 0, stream>>>(
        data, candidates, frames, height, width, phase, threshold, radius,
        excluded_edge_rows, pattern_mask, pattern_value, replaced,
        filter_reference_rows, flag_bits);
    check_cuda_launch("stem_bad_pixel_filter_int16_kernel");
  }
}

__global__ void stem_zero_flagged_float_kernel(float* data,
                                               const uint32_t* flag_bits,
                                               uint64_t total_values) {
  const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
  for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total_values; i += stride) {
    if ((flag_bits[i >> 5] >> (i & 31)) & 1u) { data[i] = 0.0f; }
  }
}

void stem_zero_flagged_float(float* data, const uint32_t* flag_bits,
                             uint32_t frames, uint32_t height, uint32_t width,
                             cudaStream_t stream) {
  const uint64_t total =
      static_cast<uint64_t>(frames) * height * static_cast<uint64_t>(width);
  if (total == 0 || data == nullptr || flag_bits == nullptr) { return; }
  const uint32_t threads = 256;
  const uint64_t required_blocks = (total + threads - 1) / threads;
  const uint32_t blocks = static_cast<uint32_t>(
      required_blocks > 65535ULL ? 65535ULL : required_blocks);
  stem_zero_flagged_float_kernel<<<blocks, threads, 0, stream>>>(data, flag_bits, total);
  check_cuda_launch("stem_zero_flagged_float_kernel");
}

}  // namespace stem
