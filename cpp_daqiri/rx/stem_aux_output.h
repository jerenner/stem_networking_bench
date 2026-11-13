/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "stem_samples.h"
#include "stem_frame_rows.h"

namespace stem {

enum class ProcessingStage {
  kRaw,
  kDarkSubtracted,
  kDarkBlr,
  kCorrected,
  kThresholded,
  kCounted,
  // RAW int16 samples after the optional bad-pixel filter (processor stage
  // before every other operation); only valid while the filter is enabled.
  kRawFiltered,
};

ProcessingStage parse_processing_stage(const std::string& value);
const char* processing_stage_name(ProcessingStage stage);
// Integer (not float32) stage outputs: raw and raw_filtered.
inline bool is_raw_integer_stage(ProcessingStage stage) {
  return stage == ProcessingStage::kRaw || stage == ProcessingStage::kRawFiltered;
}

// One-line JSON describing the bad-pixel filter ({"enabled":false} when
// unavailable). Written as the "bad_pixel_filter" attribute of every burst file
// and into every thinned-stream metadata message, so analyses can tell whether
// data were filtered. Process-wide, thread safe.
void set_bad_pixel_filter_description(const std::string& json);
std::string bad_pixel_filter_description();

// One-line JSON describing the sensor remap applied in the tile gather
// ({"name":"none",...} when off). Written as the "sensor_remap" attribute of
// every burst file and into every thinned-stream metadata message and the
// receiver state, so analyses and darks can be matched to the map in use.
void set_sensor_remap_description(const std::string& json);
std::string sensor_remap_description();

// One-line JSON of the dark / BLR state (subtract_dark_frame, apply_blr_correction, dark file ...). Written as the "processing_state"
// attribute of every burst file and into the thinned-stream metadata, so a corrected/thresholded file can be interpreted afterwards.
void set_processing_state_description(const std::string& json);
std::string processing_state_description();

struct ThresholdConfig {
  float zlp = 0.0f;
  float core_loss = 0.0f;
};

struct BurstWriterConfig {
  bool enabled = false;
  bool start_armed = true;
  ProcessingStage stage = ProcessingStage::kCorrected;
  std::string filepath_template =
      "/tmp/stem_burst_rx{receiver}_{capture}.h5";
  std::string dataset_name = "/frames";
  uint32_t buckets_per_capture = 1;
  uint64_t capture_count = 1;
  bool rearm_after_write = true;
  bool strict_complete = true;
  // Size the burst buffers for float32 and choose the file type PER CAPTURE from the stage (int16/raw type for raw and
  // raw_filtered, float32 otherwise), so the stage can be switched between integer and float at runtime without a restart.
  // Off = the old behaviour (type fixed at start by the start-up stage; a switch needs a restart).
  bool any_stage = false;
  // Persistent next free {capture} number (shared by all receivers; never decreases). Empty = scan the folder only.
  std::string capture_counter_file = "/data/.stem_burst_counter";
  ThresholdConfig threshold;
};

struct BurstRuntimeConfig {
  bool armed = false;
  ProcessingStage stage = ProcessingStage::kCorrected;
  std::string filepath_template;
  std::string dataset_name;
  uint32_t buckets_per_capture = 1;
  uint64_t capture_count = 1;
  bool rearm_after_write = true;
  bool strict_complete = true;
  ThresholdConfig threshold;
};

struct BurstRuntimeState {
  bool capability_enabled = false;
  bool armed = false;
  bool busy = false;
  bool output_float32 = false;
  SampleType output_type = SampleType::kUint16;
  uint32_t capacity_buckets = 0;
  // Next free {capture} number of this process (a coordinator uses the max over hosts as arm base).
  uint64_t next_capture_number = 0;
  BurstRuntimeConfig config;
};

struct ThinnedStreamConfig {
  bool enabled = false;
  bool start_publishing = true;
  ProcessingStage stage = ProcessingStage::kCorrected;
  std::string endpoint = "tcp://*:5556";
  std::string topic_prefix = "stem";
  double total_refresh_hz = 10.0;
  uint32_t representative_frame_index = 64;
  bool include_representative_frame = true;
  bool include_bucket_sum = true;
  // Cumulative product: float64 GPU accumulator (one per receiver) of the
  // per-bucket sums at this stream's stage, snapshotted into every published
  // product. Updated on EVERY bucket, not only the published ones.
  bool include_cumulative = true;
  uint32_t queue_depth = 2;
  ThresholdConfig threshold;
};

struct ThinnedRuntimeConfig {
  bool publishing = false;
  ProcessingStage stage = ProcessingStage::kCorrected;
  std::string topic_prefix = "stem";
  double total_refresh_hz = 10.0;
  uint32_t representative_frame_index = 64;
  bool include_representative_frame = true;
  bool include_bucket_sum = true;
  bool include_cumulative = true;
  ThresholdConfig threshold;
};

struct ThinnedRuntimeState {
  bool capability_enabled = false;
  std::string endpoint;
  uint32_t queue_depth = 0;
  ThinnedRuntimeConfig config;
};

struct BatchMetadata {
  uint32_t receiver_id = 0;
  std::string interface_name;
  uint64_t batch_index = 0;
  uint64_t first_frame = 0;
  uint32_t frames = 0;
  uint32_t received_packets = 0;
  uint32_t expected_packets = 0;
  bool complete = true;
  bool arrival_order = false;
  bool fpga_tiles = false;
  bool fpga_zlp_row_first = false;
  SampleEncoding sample_encoding = SampleEncoding::kUint16;
  FrameRowFlips row_flips;

  const char* assembly_mode() const {
    return arrival_order ? "arrival_order" : fpga_tiles ? "fpga_tiles" : "header";
  }
};

struct BurstWriterStats {
  uint64_t captures_started = 0;
  uint64_t captures_written = 0;
  uint64_t buckets_captured = 0;
  uint64_t buckets_skipped_busy = 0;
  uint64_t buckets_rejected_incomplete = 0;
  uint64_t aborted_captures = 0;
  uint64_t errors = 0;
};

class BurstWriter {
 public:
  struct Reservation {
    void* token = nullptr;
    void* device_ptr = nullptr;
    size_t bytes = 0;
    SampleType sample_type = SampleType::kUint16;
    ProcessingStage stage = ProcessingStage::kRaw;
    ThresholdConfig threshold;

    explicit operator bool() const { return token != nullptr; }
  };

  BurstWriter(const BurstWriterConfig& config, uint32_t height,
              uint32_t width, uint32_t frames_per_bucket,
              uint32_t receiver_count, SampleType raw_input_type);
  ~BurstWriter();

  BurstWriter(const BurstWriter&) = delete;
  BurstWriter& operator=(const BurstWriter&) = delete;

  bool enabled() const;
  ProcessingStage stage() const;
  BurstRuntimeState runtime_state() const;
  void configure(const BurstRuntimeConfig& config);
  // capture_index_base: optional floor for the first {capture} number of this arm (never lowers the local counter).
  void arm(uint64_t capture_index_base = 0);
  void disarm(bool abort_capture);
  std::optional<Reservation> reserve(const BatchMetadata& metadata);
  void submit_copy(const Reservation& reservation, const void* source,
                   SampleType source_type, cudaStream_t stream);
  void submit_direct(const Reservation& reservation, cudaStream_t stream);
  void drain();
  BurstWriterStats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct ThinnedStreamStats {
  uint64_t products_queued = 0;
  uint64_t products_published = 0;
  uint64_t products_coalesced = 0;
  uint64_t products_dropped_no_buffer = 0;
  uint64_t send_errors = 0;
};

class ThinnedStreamPublisher {
 public:
  struct Reservation {
    void* token = nullptr;
    float* representative_device = nullptr;
    float* sum_device = nullptr;
    ProcessingStage stage = ProcessingStage::kCorrected;
    uint32_t representative_frame_index = 0;
    bool include_representative_frame = true;
    bool include_bucket_sum = true;
    float* cumulative_device = nullptr;
    bool include_cumulative = false;
    ThresholdConfig threshold;

    explicit operator bool() const { return token != nullptr; }
  };

  // What the pipeline needs to accumulate one bucket (see begin_accumulation).
  struct AccumulationPlan {
    bool active = false;
    ProcessingStage stage = ProcessingStage::kCorrected;
    ThresholdConfig threshold;
    double* accumulator = nullptr;  // device float64, height*width
  };

  ThinnedStreamPublisher(const ThinnedStreamConfig& config, uint32_t height,
                         uint32_t width, uint32_t frames_per_bucket,
                         uint32_t receiver_count);
  ~ThinnedStreamPublisher();

  ThinnedStreamPublisher(const ThinnedStreamPublisher&) = delete;
  ThinnedStreamPublisher& operator=(const ThinnedStreamPublisher&) = delete;

  bool enabled() const;
  ProcessingStage stage() const;
  ThinnedRuntimeState runtime_state() const;
  void configure(const ThinnedRuntimeConfig& config);
  std::optional<Reservation> reserve(const BatchMetadata& metadata);
  void submit(const Reservation& reservation, cudaStream_t stream);
  void drain();
  ThinnedStreamStats stats() const;

  // Called once per bucket by the receiver thread that owns metadata.receiver_id,
  // BEFORE the stage kernels. Resets that receiver's accumulator on the stream
  // if the accumulation epoch changed (restart, stage/threshold change), updates
  // the bucket/frame counters and, when a product is reserved, stores the
  // counters in it. Returns inactive when cumulative output is off.
  AccumulationPlan begin_accumulation(
      const BatchMetadata& metadata, const std::optional<Reservation>& reservation,
      cudaStream_t stream);
  // Start a new accumulation (no receiver restart): every receiver zeroes its
  // accumulator at its next bucket. Returns the new epoch.
  uint64_t restart_accumulation();
  uint64_t accumulation_epoch() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace stem
