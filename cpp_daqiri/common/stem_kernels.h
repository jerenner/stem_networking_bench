/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * CUDA kernels shared by the daqiri-based STEM TX and RX binaries. Ports the
 * compute kernels from cpp/kernels.cu so the daqiri pipeline produces the
 * same wire layout and assembles the same in-memory frame tensors as the
 * original Holoscan StemReceiverOp.
 *
 * TX uses:
 *   - stem_tx_stamp_packet (host helper that fills a host-side packet
 *     template's STEM header at offsets 4-7)
 *   - stem_tx_update_burst_headers_kernel (per-burst GPU update of the STEM
 *     header for each packet in a burst when row numbers need to vary)
 *
 * RX uses:
 *   - stem_extract_packet_headers (port of extract_packet_headers)
 *   - stem_gather_tile_packets_by_placement (port of
 *     gather_tile_packets_by_placement; the only RX gather kernel since
 *     LBNL's FPGA emits tile-shaped payloads only)
 *
 * The processor uses:
 *   - stem_compute_blr_baseline
 *   - stem_correct_with_blr_and_mean
 *   - stem_apply_dynamic_and_valid_pixel_mask_float
 *   - stem_sum_frames_float_to_frame
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

#include "stem_packet.h"
#include "stem_samples.h"
#include "stem_frame_rows.h"

namespace stem {

// ---------------------------------------------------------------------------
// RX-side packet metadata, kept in lock-step with the Holoscan
// definitions so the two pipelines produce identical batched tensors.
// ---------------------------------------------------------------------------
struct PacketHeaderInfo {
  // For fpga_tiles: row_number/frame_index are the firmware frame counter,
  // source_id is the full byte-2 ID, row_offset is byte 3, and global_row is
  // a validity sentinel (0 or -1). Legacy semantics remain unchanged.
  uint16_t row_number;
  uint16_t source_id;
  uint16_t frame_index;
  uint16_t row_offset;
  int16_t global_row;  // -1 means invalid source_id
  uint64_t epoch_us;
};

struct PacketPlacement {
  int16_t global_row;      // row within a 1024-tall frame, -1 = invalid
  uint16_t tile_index;     // tile id within a frame (tile readout only)
  uint8_t relative_frame;  // index within the current batch of frames
  uint8_t valid;           // 0/1
};

// ---------------------------------------------------------------------------
// Tile readout geometry (mirrors cpp/kernels.cu::tile_geometry from upstream
// jerenner/stem_networking_bench `tiling` branch). A 1024 x 3840 frame is
// partitioned into 960 tiles: 192 ZLP tiles (32 x 128) in cols [0, 768) and
// 768 core tiles (128 x 32) in cols [768, 3840). Each tile carries 4096
// uint16 samples (= TILE_PAYLOAD_BYTES = 8192 B). 8 sources contribute 120
// tile packets each => 960 tile packets per frame.
// ---------------------------------------------------------------------------
// Constants live in stem_packet.h so CPU-only packet tests use this geometry.

// ---------------------------------------------------------------------------
// Host TX helpers
// ---------------------------------------------------------------------------

// Stamp the STEM 64-byte custom header into a HOST-side packet template
// buffer. `stem_header_dst` must point at the start of the 64-byte STEM
// header (i.e. the byte immediately after the 42-byte Eth+IPv4+UDP header).
// Bytes 0-3, 8-15, 24-63 are zeroed. Bytes 4-5 = row_number (u16 LE),
// bytes 6-7 = source_id (u16 LE), bytes 16-23 = epoch_us (u64 LE) for the
// optional live latency stamping path.
void stem_tx_stamp_packet(uint8_t* stem_header_dst, uint16_t row_number,
                          uint16_t source_id, uint64_t epoch_us);

// ---------------------------------------------------------------------------
// Device TX header-update helpers. Updates the STEM header bytes
// of `pkts_in_burst` packets in-place on the GPU. Each packet's gpu_bufs[i]
// pointer must be the start of the wire packet (i.e. byte 0 of the Eth
// header). `header_offset` is the offset from the start of the wire packet
// to the start of the STEM header (typically 42).
//
// `row_numbers[i]` and `source_ids[i]` are read for each packet i; both
// arrays must live in GPU memory. `epoch_us_for_first` is stamped into the
// epoch_us slot of packet 0 only (and only if it is non-zero).
// ---------------------------------------------------------------------------
void stem_tx_update_burst_headers(
    uint8_t** gpu_bufs, const uint16_t* row_numbers, const uint16_t* source_ids,
    uint32_t pkts_in_burst, uint16_t header_offset, uint64_t epoch_us_for_first,
    cudaStream_t stream);

// ---------------------------------------------------------------------------
// Device RX helpers
//
// Same APIs as cpp/kernels.{cu,cuh}, ported into the stem:: namespace so the
// daqiri RX assembles batched [frames_per_tensor, 1024, 3840] uint16 tensors
// byte-for-byte equivalent to the Holoscan StemReceiverOp output.
// ---------------------------------------------------------------------------
void stem_extract_packet_headers(uint8_t** src_ptrs, PacketHeaderInfo* headers,
                                 uint32_t num_pkts, cudaStream_t stream,
                                 bool fpga_tiles = false);

// Tile-readout placement gather: scatter each packet's available payload
// into its (ZLP or core) tile within a full
// [frames, frame_height, frame_width] uint16 plane. Mirrors
// cpp/kernels.cu::gather_tile_packets_by_placement from upstream/tiling.
//
// This is the only RX gather path now that LBNL's FPGA emits tile-shaped
// payloads exclusively; the legacy row-based gather has been removed.
//
// `available_payload_len` is the wire payload length actually present in
// each packet (e.g. 7680 for stem_daqiri_tx, which still emits row-sized
// payloads for testing). When `duplicate_prefix_to_simulate_tile_payload`
// is true and available_payload_len < TILE_PAYLOAD_BYTES, the missing tail
// samples are filled by wrapping back to the front of the payload, so the
// daqiri TX can drive the tile RX in a self-test loop.
// twos_complement_12 sign-extends payload bit 11 into int16 during this same
// gather, ignoring bits 15:12. No header bytes are decoded as samples.
// Optional row_flips reverse the entire top imaging block (32..511) and/or
// map the bottom stream's leading references to 1023..992 and imaging to
// 512..991 at placement time, never per tile. Native FPGA RX always uses both.
// Optional remap_col (3840 device uint16: native column -> sensor column) and
// remap_vflip (3840 device uint8, indexed by sensor column: 1 = flip that
// column vertically, row -> 1023 - row) apply the full sensor remap as part of
// the gather (1024x3840 frames only). Both null = no remap.
void stem_gather_tile_packets_by_placement(
    uint8_t** src_ptrs, const PacketPlacement* placements, uint8_t* dst_base,
    uint16_t available_payload_len, uint16_t header_len, uint32_t num_pkts,
    uint32_t frames, uint32_t frame_height, uint32_t frame_width,
    bool duplicate_prefix_to_simulate_tile_payload, cudaStream_t stream,
    SampleEncoding sample_encoding = SampleEncoding::kUint16,
    FrameRowFlips row_flips = {}, const uint16_t* remap_col = nullptr,
    const uint8_t* remap_vflip = nullptr);

// Processor kernels mirror the fused Holoscan correction path. BLR is
// estimated from the unmodified input (optionally dark-subtracted), then the
// conversion, dark subtraction, BLR subtraction, and batch mean are performed
// in one pass for uint16, decoded int16, or float32 input.
// BLR window: blr_edge_skip rows (pattern + meta = 2 on the detector) are skipped at the detector edge of each
// half, then blr_rows rows are averaged (top rows 2..31, bottom rows 992..1021 for 2 + 30).
void stem_compute_blr_baseline(
    const int16_t* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream);

void stem_compute_blr_baseline(
    const uint16_t* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream);

void stem_compute_blr_baseline(
    const float* input, const float* dark_frame, float* baseline,
    uint32_t frames, uint32_t height, uint32_t width, uint32_t blr_rows,
    uint32_t blr_edge_skip, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, cudaStream_t stream);

void stem_correct_with_blr_and_mean(
    const int16_t* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream);

void stem_correct_with_blr_and_mean(
    const uint16_t* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream);

void stem_correct_with_blr_and_mean(
    const float* input, const float* dark_frame, const float* blr_baseline,
    float* output, float* batch_mean, uint32_t frames, uint32_t height,
    uint32_t width, uint32_t zlp_width, uint32_t zlp_group_columns,
    uint32_t core_group_columns, bool subtract_dark, bool apply_blr,
    bool compute_batch_mean, cudaStream_t stream);

void stem_apply_dynamic_and_valid_pixel_mask_float(
    float* input, const float* batch_mean, const float* valid_pixel_mask,
    uint32_t frames, uint32_t height, uint32_t width,
    uint32_t median_window_pixels, float threshold_ratio,
    float threshold_offset, uint32_t excluded_edge_rows,
    bool apply_dynamic_mask, bool two_sided, bool apply_valid_pixel_mask,
    cudaStream_t stream);

void stem_apply_valid_pixel_mask_float(
    float* input, const float* valid_pixel_mask, uint32_t frames,
    uint32_t height, uint32_t width, cudaStream_t stream);

void stem_sum_frames_float_to_frame(const float* input, float* output,
                                    uint32_t frames, uint32_t height,
                                    uint32_t width, cudaStream_t stream);

// Positive thresholding keeps the corrected analog value when it exceeds the
// configured detector-region threshold and writes zero otherwise.
void stem_threshold_frames_float(const float* input, float* output,
                                 uint32_t frames, uint32_t height,
                                 uint32_t width, uint32_t zlp_width,
                                 float zlp_threshold, float core_threshold,
                                 cudaStream_t stream);

// Produce the live-view products without materializing another frame batch.
// Both outputs are float32 so raw sums cannot overflow a 16-bit integer. Either output
// pointer may be null when that product is disabled.
void stem_extract_representative_and_sum(
    const int16_t* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream,
    double* accumulator = nullptr, float* cumulative = nullptr,
    const uint32_t* zero_bits = nullptr);

void stem_extract_representative_and_sum(
    const uint16_t* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream,
    double* accumulator = nullptr, float* cumulative = nullptr,
    const uint32_t* zero_bits = nullptr);

void stem_extract_representative_and_sum(
    const float* input, const float* dark_frame, float* representative,
    float* sum, uint32_t frames, uint32_t height, uint32_t width,
    uint32_t representative_frame_index, bool subtract_dark,
    bool apply_threshold, uint32_t zlp_width, float zlp_threshold,
    float core_threshold, cudaStream_t stream,
    double* accumulator = nullptr, float* cumulative = nullptr,
    const uint32_t* zero_bits = nullptr);

// Bad-pixel ("quantized dot") filter for RAW int16 frames, in place.
// A pixel is replaced when ALL hold: candidates[pixel] != 0, (value & pattern_mask) == pattern_value (16-bit view, so
// 128k-4 values including negative ones match 0x7F/0x7C), it lies inside the imaging rows of its half
// (excluded_edge_rows are skipped at the top of the top half and the bottom of the bottom half), and
// |value - local median| > threshold. The local median is taken over the pixels of the same half-column within +-radius
// rows (self excluded, exact zeros = zero-filled missing data excluded; with an even count the floor of the mean of the middle two);
// at an edge fewer neighbours are used, down to one. radius is 1..4.
// Deterministic: rows are processed in three launches (row % 3 == 0, 1, 2); pixels handled in one launch are >= 3 rows
// apart, so no thread reads a pixel another thread of the same launch writes. A later phase therefore sees replacements
// made by an earlier phase (the CPU reference in scripts/bad_pixel_filter_ref.py does exactly the same).
// `replaced` (device, may be null) is incremented once per replaced pixel.
// `filter_reference_rows`: when true the reference/BLR rows (the `excluded_edge_rows` rows at the top of the top half and at the
// bottom of the bottom half) are filtered too, each block as its OWN region (neighbours never cross into the imaging rows, whose
// level differs); when false they are skipped as before.
// `flag_bits` (device, may be null; bit i = frame*height*width + pixel, caller zeroes it first) gets one bit per replaced
// sample, so later stages can set exactly those samples to 0 after the dark subtraction (stem_zero_flagged_float and the
// `zero_bits` argument of stem_extract_representative_and_sum).
void stem_bad_pixel_filter_int16(int16_t* data, const uint8_t* candidates,
                                 uint32_t frames, uint32_t height,
                                 uint32_t width, uint32_t threshold,
                                 uint32_t radius, uint32_t excluded_edge_rows,
                                 uint32_t pattern_mask, uint32_t pattern_value,
                                 unsigned long long* replaced,
                                 bool filter_reference_rows,
                                 uint32_t* flag_bits, cudaStream_t stream);

// Set every sample whose flag bit is set to 0.0f (float frames [frames, height, width]).
void stem_zero_flagged_float(float* data, const uint32_t* flag_bits,
                             uint32_t frames, uint32_t height, uint32_t width,
                             cudaStream_t stream);

}  // namespace stem
