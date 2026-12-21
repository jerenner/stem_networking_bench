/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * stem_daqiri_rx: daqiri-based RX that assembles STEM-format UDP packets into
 * batched GPU frame tensors of shape
 *   [frames_per_tensor, 1024, 3840] uint16 or decoded int16
 *
 * Reassembly is tile-readout only (mirrors upstream/tiling): each packet
 * is scattered into its (ZLP or core) tile within the 1024 x 3840 frame
 * plane via stem_gather_tile_packets_by_placement. The legacy row-based
 * gather was removed because LBNL's FPGA can only emit tile-shaped
 * payloads.
 *
 * Port of the essentials of cpp/stem_receiver_op.h. Two important pieces
 * of the Holoscan original are mirrored here so that parity is even possible:
 *
 *   1. Burst lifetime via std::shared_ptr<BurstHolder>. A burst is only
 *      released when no PacketEntry still references it. That lets future
 *      packets (out-of-current-window) survive a batch close instead of
 *      being silently dropped.
 *   2. A pending_packets_ list that retains future packets between
 *      batches. When the window slides, those packets become in-window
 *      and feed the next gather kernel.
 *
 * The output frame tensor is allocated once at startup and reused. Optional
 * runtime controls include per-packet epoch_us latency capture and a
 * dark-correct CUDA stage.
 */
#include <cuda_runtime.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <ctime>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef STEM_DAQIRI_HAVE_HDF5
#include <H5Cpp.h>
#endif

#include <daqiri/daqiri.h>

#include "stem_arrival_order.h"
#include "stem_aux_output.h"
#include "stem_control_server.h"
#include "stem_counted_output.h"
#include "stem_fpga_tiles.h"
#include "stem_hdf5_lock.h"
#include "stem_kernels.h"
#include "stem_lookback_tap.h"
#include "stem_packet.h"
#include "stem_sensor_remap.h"
#include "stem_synthetic_source.h"
#include "stem_synthetic_spectrum.h"
#include "stem_tile_payload.h"

namespace {

constexpr int kSupervisorRestartExitCode = 75;

constexpr size_t kMaxLatencySamples = 1'000'000;  // cap so RX doesn't blow RAM

struct WriterConfig {
  std::string filepath = "/tmp/stem_daqiri_rx.h5";
  std::string dataset_name = "/processed";
  bool noop = true;
  uint32_t num_concurrent = 3;
};

struct ProcessorConfig {
  bool noop = true;
  // Always run the float32 processing path and keep the dark (zero-filled until one is loaded) and the BLR baseline buffers
  // allocated, so subtract_dark_frame / apply_blr_correction can be switched and a dark loaded AT RUNTIME (set_runtime
  // processor.*) without a restart. Costs GPU memory and one float pass per bucket. Off = the old start-up-only behaviour.
  bool always_float = false;
  bool subtract_dark_frame = false;
  std::string dark_frame_path;
  std::string dark_frame_dataset = "/processed";
  bool apply_valid_pixel_mask = false;
  std::string valid_pixel_mask_dataset = "/valid_pixel_mask";
  bool apply_blr_correction = false;
  uint32_t blr_rows = 30;
  // Detector reference block per half = pattern row + meta row + 30 BLR rows; the first blr_edge_skip_rows rows at the
  // detector edge are NOT part of the BLR baseline (0 restores the old window that included them).
  uint32_t blr_edge_skip_rows = 2;
  uint32_t blr_zlp_width = 768;
  uint32_t blr_zlp_group_columns = 4;
  uint32_t blr_core_group_columns = 16;
  bool apply_dynamic_half_column_mask = false;
  uint32_t dynamic_mask_median_window_pixels = 31;
  float dynamic_mask_threshold_ratio = 1.0f;
  float dynamic_mask_threshold_offset = 500.0f;
  uint32_t dynamic_mask_excluded_edge_rows = 32;
  bool dynamic_mask_two_sided = true;
};

struct ReplayerConfig {
  std::string filepath;
  std::string dataset_name = "/frames";
  bool repeat = false;
  uint64_t count = 0;
  uint64_t start_frame = 0;
  uint32_t frames_per_tensor = 128;
};

// ===========================================================================
// Crisp CUDA error reporting. The live RX runtime is supposed to touch
// GPUDirect; silent failures here would surface as "0 frames assembled" at
// the end of the run with no breadcrumb.
// ===========================================================================
inline void stem_cuda_check(cudaError_t err, const char* stmt, const char* file,
                            int line) {
  if (err == cudaSuccess) { return; }
  throw std::runtime_error(std::string("STEM_CUDA_TRY failed at ") + file +
                           ":" + std::to_string(line) + ": " + stmt + " -> " +
                           cudaGetErrorString(err) + " (" +
                           std::to_string(static_cast<int>(err)) + ")");
}

#define STEM_CUDA_TRY(stmt) \
  do { stem_cuda_check((stmt), #stmt, __FILE__, __LINE__); } while (0)

// ---------------------------------------------------------------------------
// stem_rx YAML block.
// ---------------------------------------------------------------------------
struct StemRxConfig {
  std::string interface_name = "rx_port";
  uint32_t receiver_id = 0;

  // Frame batching: how many full 1024x3840 frames are gathered into one
  // emitted output tensor. Matches cpp/stem_receiver_op.h frames_per_tensor.
  uint32_t frames_per_tensor = 128;

  // Outer headers before the STEM header or headerless detector payload.
  // Eth+IPv4+UDP = 42 bytes without VLAN tags or IPv4 options.
  uint16_t header_size = stem::L4_HEADER_SIZE;

  // Diagnostic arrival-order assembly can skip 64 custom bytes or treat
  // the entire UDP payload as detector data when no STEM header is present.
  uint16_t stem_header_size = stem::STEM_HEADER_SIZE;
  bool assemble_by_arrival = false;

  bool fpga_tile_headers = false;
  bool fpga_zlp_row_first = false;
  std::vector<uint16_t> expected_tile_ids;
  std::array<bool, 256> expected_tile_id_enabled{};

  // Detector-data bytes after stem_header_size custom bytes. Zero selects the
  // legacy/native default from tile_duplicate_prefix_to_simulate_payload.
  uint16_t payload_size = 0;
  stem::SampleEncoding sample_encoding = stem::SampleEncoding::kUint16;

  // Active source ID bitmask. 0xff (255) accepts all 8 sources.
  uint32_t expected_source_mask = 0xff;

  // How many "out-of-window" future packets we'll accept before closing the
  // current batch early. Matches stem_receiver_op.h batch_close_slack_packets.
  uint32_t batch_close_slack_packets = 512;

  // Optional run-duration cap in seconds. < 0 means run until SIGINT.
  double total_time_to_recv_s = 30.0;

  // Live latency measurement: read epoch_us from packets stamped by the TX and
  // compute now - epoch_us. We only sample at (source_id == 0, row_offset == 0)
  // packets because those are the deterministic "frame start" packets in the
  // STEM TX -- avoids the stale-stamp races on mbuf pool rotation.
  bool capture_latency = false;

  // Spark/unified-memory keeps CPU header reads. IGX/dGPU device memory uses
  // a GPU header extraction kernel plus header-only DtoH metadata copy.
  bool gpu_header_extract = false;

  // Header/data split mode: daqiri RX queue writes the L2/L3/L4+STEM header
  // into segment 0 and the tile payload into segment 1. This lets IGX steer
  // payload bytes directly into device memory while keeping headers CPU
  // readable.
  bool hds = false;

  // Tile-readout reassembly (the only path; mirrors upstream/tiling
  // cpp/run_with_network_fpga.yaml). The RX reinterprets each packet's
  // (source_id, row_offset) as a tile_index (compacted
  // source_ordinal * 120 + row_offset) and scatters payloads into a full
  // [frames, FRAME_HEIGHT, FRAME_WIDTH] uint16 plane using the ZLP/core
  // tile geometry. row_offset >= 120 is dropped (counted as
  // `tile dropped pkts`). The legacy row-based reassembly path was
  // removed because LBNL's FPGA cannot emit row-shaped payloads.
  //
  // When the daqiri test TX still carries 3840-sample row payloads but we
  // want to fill a 4096-sample tile, wrap the first 256 samples to the end
  // of the tile. Matches Holoscan's tile_duplicate_prefix_to_simulate_payload
  // knob. Set to false when the source is the real FPGA (full tile payloads).
  bool tile_duplicate_prefix_to_simulate_payload = true;

  bool synthetic_source = false;
  stem::SyntheticConfig synthetic;
  stem::SyntheticSpectrumConfig synthetic_spectrum;  // payload_pattern: spectrum

  ProcessorConfig processor;
  WriterConfig writer;

  // Sensor remap applied in the tile gather (null = none). Shared by all
  // receivers; selected at start-up (top-level YAML sensor_remap.map).
  std::shared_ptr<const stem::SensorRemap> sensor_remap;
  std::string sensor_remap_description_json = "{\"name\":\"none\",\"enabled\":false}";  // published ONCE by main()

  uint16_t effective_payload_size() const {
    return stem::resolve_tile_payload_size(
        payload_size, tile_duplicate_prefix_to_simulate_payload);
  }

  stem::FrameRowFlips frame_row_flips() const {
    return fpga_tile_headers ? stem::fpga_detector_row_flips()
                             : stem::FrameRowFlips{};
  }

  uint32_t expected_packets_per_frame() const {
    return fpga_tile_headers
               ? static_cast<uint32_t>(expected_tile_ids.size()) *
                     stem::FPGA_TILES_PER_LINK
               : __builtin_popcount(expected_source_mask & 0xffu) *
                     stem::TILE_PACKETS_PER_SOURCE;
  }

  bool protect_gather_inputs() const {
    return assemble_by_arrival || fpga_tile_headers;
  }
};

WriterConfig parse_writer_cfg(const YAML::Node& root) {
  WriterConfig cfg;
  if (!root["writer"]) { return cfg; }
  const auto wr = root["writer"];
  cfg.filepath = wr["filepath"].as<std::string>(cfg.filepath);
  cfg.dataset_name = wr["dataset_name"].as<std::string>(cfg.dataset_name);
  cfg.noop = wr["noop"].as<bool>(cfg.noop);
  cfg.num_concurrent = wr["num_concurrent"].as<uint32_t>(cfg.num_concurrent);
  if (cfg.num_concurrent == 0) { cfg.num_concurrent = 1; }
  return cfg;
}

ProcessorConfig parse_processor_cfg(const YAML::Node& root,
                                    const YAML::Node& legacy_rx) {
  ProcessorConfig cfg;

  if (legacy_rx) {
    cfg.subtract_dark_frame =
        legacy_rx["subtract_dark"].as<bool>(cfg.subtract_dark_frame);
    cfg.subtract_dark_frame =
        legacy_rx["subtract_dark_frame"].as<bool>(cfg.subtract_dark_frame);
    cfg.apply_valid_pixel_mask = legacy_rx["apply_valid_pixel_mask"].as<bool>(
        cfg.apply_valid_pixel_mask);
  }

  if (root["processor"]) {
    const auto p = root["processor"];
    cfg.noop = p["noop"].as<bool>(cfg.noop);
    cfg.always_float = p["always_float"].as<bool>(cfg.always_float);
    cfg.subtract_dark_frame =
        p["subtract_dark_frame"].as<bool>(cfg.subtract_dark_frame);
    cfg.dark_frame_path =
        p["dark_frame_path"].as<std::string>(cfg.dark_frame_path);
    cfg.dark_frame_dataset =
        p["dark_frame_dataset"].as<std::string>(cfg.dark_frame_dataset);
    cfg.apply_valid_pixel_mask =
        p["apply_valid_pixel_mask"].as<bool>(cfg.apply_valid_pixel_mask);
    cfg.valid_pixel_mask_dataset =
        p["valid_pixel_mask_dataset"].as<std::string>(
            cfg.valid_pixel_mask_dataset);
    cfg.apply_blr_correction =
        p["apply_blr_correction"].as<bool>(cfg.apply_blr_correction);
    cfg.blr_rows = p["blr_rows"].as<uint32_t>(cfg.blr_rows);
    cfg.blr_edge_skip_rows =
        p["blr_edge_skip_rows"].as<uint32_t>(cfg.blr_edge_skip_rows);
    cfg.blr_zlp_width =
        p["blr_zlp_width"].as<uint32_t>(cfg.blr_zlp_width);
    cfg.blr_zlp_group_columns = p["blr_zlp_group_columns"].as<uint32_t>(
        cfg.blr_zlp_group_columns);
    cfg.blr_core_group_columns = p["blr_core_group_columns"].as<uint32_t>(
        cfg.blr_core_group_columns);
    cfg.apply_dynamic_half_column_mask =
        p["apply_dynamic_half_column_mask"].as<bool>(
            cfg.apply_dynamic_half_column_mask);
    cfg.dynamic_mask_median_window_pixels =
        p["dynamic_mask_median_window_pixels"].as<uint32_t>(
            cfg.dynamic_mask_median_window_pixels);
    cfg.dynamic_mask_threshold_ratio =
        p["dynamic_mask_threshold_ratio"].as<float>(
            cfg.dynamic_mask_threshold_ratio);
    cfg.dynamic_mask_threshold_offset =
        p["dynamic_mask_threshold_offset"].as<float>(
            cfg.dynamic_mask_threshold_offset);
    cfg.dynamic_mask_excluded_edge_rows =
        p["dynamic_mask_excluded_edge_rows"].as<uint32_t>(
            cfg.dynamic_mask_excluded_edge_rows);
    cfg.dynamic_mask_two_sided = p["dynamic_mask_two_sided"].as<bool>(
        cfg.dynamic_mask_two_sided);
  }

  return cfg;
}

stem::ThresholdConfig parse_threshold_cfg(const YAML::Node& node) {
  stem::ThresholdConfig cfg;
  if (!node) { return cfg; }
  cfg.zlp = node["zlp"].as<float>(cfg.zlp);
  cfg.core_loss = node["core_loss"].as<float>(cfg.core_loss);
  return cfg;
}

stem::BurstWriterConfig parse_burst_writer_cfg(const YAML::Node& root) {
  stem::BurstWriterConfig cfg;
  if (!root["burst_writer"]) { return cfg; }
  const auto node = root["burst_writer"];
  cfg.enabled = node["enabled"].as<bool>(cfg.enabled);
  cfg.start_armed = node["start_armed"].as<bool>(cfg.start_armed);
  cfg.stage = stem::parse_processing_stage(
      node["processing_stage"].as<std::string>(
          stem::processing_stage_name(cfg.stage)));
  cfg.filepath_template = node["filepath_template"].as<std::string>(
      cfg.filepath_template);
  cfg.dataset_name =
      node["dataset_name"].as<std::string>(cfg.dataset_name);
  cfg.buckets_per_capture = node["buckets_per_capture"].as<uint32_t>(
      cfg.buckets_per_capture);
  cfg.capture_count =
      node["capture_count"].as<uint64_t>(cfg.capture_count);
  cfg.rearm_after_write =
      node["rearm_after_write"].as<bool>(cfg.rearm_after_write);
  cfg.strict_complete =
      node["strict_complete"].as<bool>(cfg.strict_complete);
  cfg.any_stage = node["any_stage"].as<bool>(cfg.any_stage);
  cfg.capture_counter_file = node["capture_counter_file"].as<std::string>(
      cfg.capture_counter_file);
  cfg.threshold = parse_threshold_cfg(node["threshold"]);
  return cfg;
}

stem::ThinnedStreamConfig parse_thinned_stream_cfg(const YAML::Node& root) {
  stem::ThinnedStreamConfig cfg;
  if (!root["thinned_stream"]) { return cfg; }
  const auto node = root["thinned_stream"];
  cfg.enabled = node["enabled"].as<bool>(cfg.enabled);
  cfg.start_publishing =
      node["start_publishing"].as<bool>(cfg.start_publishing);
  cfg.stage = stem::parse_processing_stage(
      node["processing_stage"].as<std::string>(
          stem::processing_stage_name(cfg.stage)));
  cfg.endpoint = node["endpoint"].as<std::string>(cfg.endpoint);
  cfg.topic_prefix =
      node["topic_prefix"].as<std::string>(cfg.topic_prefix);
  cfg.total_refresh_hz =
      node["total_refresh_hz"].as<double>(cfg.total_refresh_hz);
  cfg.representative_frame_index =
      node["representative_frame_index"].as<uint32_t>(
          cfg.representative_frame_index);
  cfg.include_representative_frame =
      node["include_representative_frame"].as<bool>(
          cfg.include_representative_frame);
  cfg.include_bucket_sum = node["include_bucket_sum"].as<bool>(
      cfg.include_bucket_sum);
  cfg.include_cumulative = node["include_cumulative"].as<bool>(
      cfg.include_cumulative);
  cfg.queue_depth =
      node["queue_depth"].as<uint32_t>(cfg.queue_depth);
  cfg.threshold = parse_threshold_cfg(node["threshold"]);
  return cfg;
}

stem::SyntheticSpectrumConfig parse_synthetic_spectrum_cfg(const YAML::Node& node) {
  stem::SyntheticSpectrumConfig cfg;
  if (!node) {
    throw std::runtime_error("synthetic.payload_pattern spectrum needs a synthetic.spectrum block");
  }
  cfg.model_dir = node["model_dir"].as<std::string>("");
  if (cfg.model_dir.empty()) {
    throw std::runtime_error("synthetic.spectrum.model_dir is required");
  }
  cfg.seed = node["seed"].as<uint64_t>(cfg.seed);
  cfg.dose_scale = node["dose_scale"].as<double>(cfg.dose_scale);
  if (!std::isfinite(cfg.dose_scale) || cfg.dose_scale < 0) {
    throw std::runtime_error("synthetic.spectrum.dose_scale must be >= 0");
  }
  const auto events = node["events"];
  for (size_t i = 0; events && i < events.size(); ++i) {
    const auto e = events[i];
    stem::SyntheticSpectrumEvent event;
    event.label = e["label"].as<std::string>("");
    event.start_frame = e["start_frame"].as<uint64_t>();
    event.frames = e["frames"].as<uint64_t>();
    event.every_frames = e["every_frames"].as<uint64_t>(0);
    event.count = e["count"].as<uint64_t>(event.every_frames ? 0 : 1);
    event.scene = e["scene"].as<uint32_t>(0);
    if (e["window_eV"]) {
      event.has_window = true;
      event.lo_eV = e["window_eV"][0].as<double>();
      event.hi_eV = e["window_eV"][1].as<double>();
    }
    event.scale = e["scale"].as<double>(1.0);
    event.ramp_frames = e["ramp_frames"].as<uint64_t>(0);
    if (event.frames == 0 || (event.every_frames && event.every_frames <= event.frames) ||
        !std::isfinite(event.scale) || event.scale < 0 ||
        (event.has_window && !(event.lo_eV < event.hi_eV))) {
      throw std::runtime_error("synthetic.spectrum event '" + event.label +
                               "': need frames > 0, every_frames > frames (or 0), scale >= 0, "
                               "window_eV [lo, hi] with lo < hi");
    }
    cfg.events.push_back(event);
  }
  return cfg;
}

stem::LookbackTapConfig parse_lookback_cfg(const YAML::Node& root) {
  stem::LookbackTapConfig cfg;
  if (!root["lookback"]) { return cfg; }
  const auto node = root["lookback"];
  cfg.enabled = node["enabled"].as<bool>(cfg.enabled);
  cfg.plan_dir = node["plan_dir"].as<std::string>(cfg.plan_dir);
  cfg.capture_dir = node["capture_dir"].as<std::string>(cfg.capture_dir);
  cfg.dump_dir = node["dump_dir"].as<std::string>(cfg.dump_dir);
  cfg.dump_spectra = node["dump_spectra"].as<bool>(cfg.dump_spectra);
  cfg.dump_extra = node["dump_extra"].as<bool>(cfg.dump_extra);
  cfg.engine = node["engine"].as<std::string>(cfg.engine);
  cfg.report_path = node["report_path"].as<std::string>(cfg.report_path);
  cfg.ring_buckets = node["ring_buckets"].as<int>(cfg.ring_buckets);
  cfg.result_ring_buckets = node["result_ring_buckets"].as<int>(cfg.result_ring_buckets);
  cfg.staging_buckets = node["staging_buckets"].as<int>(cfg.staging_buckets);
  cfg.max_inflight = node["max_inflight"].as<int>(cfg.max_inflight);
  cfg.copy_piece_frames = node["copy_piece_frames"].as<int>(cfg.copy_piece_frames);
  if (cfg.enabled && cfg.plan_dir.empty()) {
    throw std::runtime_error("lookback.plan_dir is required when lookback.enabled is true");
  }
  return cfg;
}

// Settings of the `counting` block that can also change at run time.
void apply_counting_node(stem::CountedOutputRuntime& value, const YAML::Node& node) {
  auto& threshold = value.thresholds;
  threshold.method = stem::parse_counting_method(
      node["method"].as<std::string>(stem::counting_method_name(threshold.method)));
  threshold.low = node["low"].as<double>(threshold.low);
  threshold.high = node["high"].as<double>(threshold.high);
  threshold.zlp_low = node["zlp_low"].as<double>(threshold.zlp_low);
  threshold.zlp_high = node["zlp_high"].as<double>(threshold.zlp_high);
  threshold.excluded_edge_rows =
      node["excluded_edge_rows"].as<uint32_t>(threshold.excluded_edge_rows);
  threshold.select = stem::parse_counting_selection(
      node["select"].as<std::string>(stem::counting_selection_name(threshold.select)));
  threshold.cluster_low = node["cluster_low"].as<double>(threshold.cluster_low);
  threshold.pristine_max_size =
      node["pristine_max_size"].as<uint32_t>(threshold.pristine_max_size);
  threshold.pristine_max_length =
      node["pristine_max_length"].as<double>(threshold.pristine_max_length);
  value.centroid = node["centroid"].as<bool>(value.centroid);
  value.cluster = node["cluster"].as<bool>(value.cluster);
  value.patch = node["patch"].as<uint32_t>(value.patch);
  value.format = stem::parse_counted_format(
      node["format"].as<std::string>(stem::counted_format_name(value.format)));
  value.filepath_template =
      node["filepath_template"].as<std::string>(value.filepath_template);
  value.max_frames = node["max_frames"].as<uint64_t>(value.max_frames);
  if (node["scan_shape"]) {
    const auto shape = node["scan_shape"].as<std::vector<uint32_t>>();
    if (!shape.empty() && shape.size() != 2) {
      throw std::runtime_error("counting.scan_shape must be [rows, columns] or []");
    }
    value.scan_rows = shape.empty() ? 0 : shape[0];
    value.scan_columns = shape.empty() ? 0 : shape[1];
  }
  value.frames_per_position =
      node["frames_per_position"].as<uint32_t>(value.frames_per_position);
}

stem::CountedOutputConfig parse_counting_cfg(const YAML::Node& root) {
  stem::CountedOutputConfig cfg;
  if (!root["counting"]) { return cfg; }
  const auto node = root["counting"];
  cfg.enabled = node["enabled"].as<bool>(cfg.enabled);
  cfg.start_recording = node["start_recording"].as<bool>(cfg.start_recording);
  cfg.max_events_per_frame =
      node["max_events_per_frame"].as<uint32_t>(cfg.max_events_per_frame);
  cfg.buffers_per_receiver =
      node["buffers_per_receiver"].as<uint32_t>(cfg.buffers_per_receiver);
  cfg.host_buffer_mb = node["host_buffer_mb"].as<uint32_t>(cfg.host_buffer_mb);
  cfg.capture_counter_file =
      node["capture_counter_file"].as<std::string>(cfg.capture_counter_file);
  apply_counting_node(cfg.runtime, node);
  return cfg;
}

stem::ControlServerConfig parse_control_cfg(const YAML::Node& root) {
  stem::ControlServerConfig cfg;
  if (!root["control"]) { return cfg; }
  const auto node = root["control"];
  cfg.enabled = node["enabled"].as<bool>(cfg.enabled);
  cfg.endpoint = node["endpoint"].as<std::string>(cfg.endpoint);
  cfg.runtime_config_path = node["runtime_config_path"].as<std::string>(
      cfg.runtime_config_path);
  return cfg;
}

bool processor_produces_float(const ProcessorConfig& processor) {
  return processor.always_float || !processor.noop || processor.subtract_dark_frame ||
         processor.apply_valid_pixel_mask || processor.apply_blr_correction ||
         processor.apply_dynamic_half_column_mask;
}

void validate_processing_stage(stem::ProcessingStage stage,
                               const ProcessorConfig& processor,
                               const stem::ThresholdConfig& threshold,
                               const std::string& label) {
  if (stage == stem::ProcessingStage::kCounted) {
    throw std::runtime_error(
        label + ".processing_stage=counted is reserved but not implemented");
  }
  if (stage == stem::ProcessingStage::kDarkSubtracted &&
      !processor.subtract_dark_frame) {
    throw std::runtime_error(label +
                             ".processing_stage=dark_subtracted requires "
                             "processor.subtract_dark_frame=true");
  }
  if (stage == stem::ProcessingStage::kDarkBlr &&
      (!processor.subtract_dark_frame || !processor.apply_blr_correction)) {
    throw std::runtime_error(
        label + ".processing_stage=dark_blr requires dark subtraction and "
                "BLR correction");
  }
  if ((stage == stem::ProcessingStage::kCorrected ||
       stage == stem::ProcessingStage::kThresholded) &&
      !processor_produces_float(processor)) {
    throw std::runtime_error(label +
                             ".processing_stage requires a float32 processor "
                             "path");
  }
  if (stage == stem::ProcessingStage::kThresholded &&
      (threshold.zlp < 0.0f || threshold.core_loss < 0.0f)) {
    throw std::runtime_error(label +
                             ".threshold values must be non-negative");
  }
}

void validate_auxiliary_outputs(
    const ProcessorConfig& processor, const WriterConfig& writer,
    const stem::BurstWriterConfig& burst,
    const stem::ThinnedStreamConfig& thinned) {
  if (burst.enabled) {
    if (!writer.noop) {
      throw std::runtime_error(
          "continuous writer and burst_writer cannot both be enabled; set "
          "writer.noop=true for controlled burst acquisition");
    }
    validate_processing_stage(burst.stage, processor, burst.threshold,
                              "burst_writer");
  }
  if (thinned.enabled) {
    if (thinned.total_refresh_hz < 0.0) {
      throw std::runtime_error(
          "thinned_stream.total_refresh_hz must be non-negative (0 means "
          "publish every round-robin opportunity)");
    }
    validate_processing_stage(thinned.stage, processor, thinned.threshold,
                              "thinned_stream");
  }
}

void validate_counting(const stem::CountedOutputConfig& counting, const WriterConfig& writer) {
  if (counting.enabled && !writer.noop) {
    throw std::runtime_error("the continuous writer and counting cannot both be enabled; set "
                             "writer.noop=true");
  }
}

void print_counting_summary(const stem::CountedOutputState& counting) {
  if (!counting.capability_enabled) { return; }
  std::printf("  counted files    : %lu written, %lu errors (last: %s)\n",
              static_cast<unsigned long>(counting.files_written),
              static_cast<unsigned long>(counting.errors), counting.current_file.c_str());
  std::printf("  counted frames   : %lu frames, %lu events in the last recording\n",
              static_cast<unsigned long>(counting.frames),
              static_cast<unsigned long>(counting.events));
  std::printf("  counted losses   : %lu buckets dropped, %lu frames overflowed, %lu incomplete "
              "buckets\n",
              static_cast<unsigned long>(counting.buckets_dropped),
              static_cast<unsigned long>(counting.frames_overflowed),
              static_cast<unsigned long>(counting.incomplete_buckets));
}

void apply_stem_rx_node(StemRxConfig& cfg, const YAML::Node& rx) {
  if (!rx) { return; }
  cfg.interface_name = rx["interface_name"].as<std::string>(cfg.interface_name);
  cfg.frames_per_tensor =
      rx["frames_per_tensor"].as<uint32_t>(cfg.frames_per_tensor);
  cfg.header_size = rx["header_size"].as<uint16_t>(cfg.header_size);
  cfg.stem_header_size =
      rx["stem_header_size"].as<uint16_t>(cfg.stem_header_size);
  cfg.assemble_by_arrival =
      rx["assemble_by_arrival"].as<bool>(cfg.assemble_by_arrival);
  if (rx["sample_encoding"]) {
    cfg.sample_encoding = stem::parse_sample_encoding(
        rx["sample_encoding"].as<std::string>());
  }
  if (rx["flip_top_imaging_rows"] || rx["flip_bottom_reference_rows"]) {
    throw std::runtime_error(
        "detector row flips are fixed for header_format=fpga_tiles; "
        "remove flip_top_imaging_rows and flip_bottom_reference_rows from the RX config");
  }
  if (rx["header_format"]) {
    const auto format = rx["header_format"].as<std::string>();
    if (format != "legacy" && format != "fpga_tiles") {
      throw std::runtime_error("stem_rx.header_format must be legacy or fpga_tiles");
    }
    cfg.fpga_tile_headers = format == "fpga_tiles";
  }
  if (rx["fpga_zlp_slot_order"]) {
    const auto order = rx["fpga_zlp_slot_order"].as<std::string>();
    if (order != "read_then_row" && order != "row_then_read") {
      throw std::runtime_error(
          "stem_rx.fpga_zlp_slot_order must be read_then_row or row_then_read");
    }
    cfg.fpga_zlp_row_first = order == "row_then_read";
  }
  if (rx["expected_tile_ids"]) {
    cfg.expected_tile_ids = rx["expected_tile_ids"].as<std::vector<uint16_t>>();
    cfg.expected_tile_id_enabled.fill(false);
    for (const auto id : cfg.expected_tile_ids) {
      if (!stem::valid_fpga_tile_id(id) || cfg.expected_tile_id_enabled[id]) {
        throw std::runtime_error(
            "stem_rx.expected_tile_ids must contain unique IDs in 0..29 or 128..157");
      }
      cfg.expected_tile_id_enabled[id] = true;
    }
  }
  if (rx["payload_size"]) {
    cfg.payload_size = rx["payload_size"].as<uint16_t>();
    stem::validate_tile_payload_size(cfg.payload_size);
  }
  cfg.expected_source_mask =
      rx["expected_source_mask"].as<uint32_t>(cfg.expected_source_mask);
  cfg.batch_close_slack_packets = rx["batch_close_slack_packets"].as<uint32_t>(
      cfg.batch_close_slack_packets);
  cfg.total_time_to_recv_s =
      rx["total_time_to_recv"].as<double>(cfg.total_time_to_recv_s);
  cfg.capture_latency = rx["capture_latency"].as<bool>(cfg.capture_latency);
  cfg.gpu_header_extract =
      rx["gpu_header_extract"].as<bool>(cfg.gpu_header_extract);
  cfg.hds = rx["hds"].as<bool>(cfg.hds);
  cfg.tile_duplicate_prefix_to_simulate_payload =
      rx["tile_duplicate_prefix_to_simulate_payload"].as<bool>(
          cfg.tile_duplicate_prefix_to_simulate_payload);
}

void validate_stem_rx_cfg(const StemRxConfig& cfg) {
  stem::validate_tile_payload_size(cfg.effective_payload_size());
  if (cfg.synthetic_source &&
      cfg.sample_encoding != stem::SampleEncoding::kUint16) {
    throw std::runtime_error("synthetic input requires sample_encoding=uint16");
  }
  if (cfg.fpga_tile_headers &&
      (cfg.assemble_by_arrival || cfg.synthetic_source || cfg.capture_latency ||
       cfg.stem_header_size != stem::STEM_HEADER_SIZE ||
       cfg.effective_payload_size() != stem::TILE_PAYLOAD_BYTES ||
       cfg.tile_duplicate_prefix_to_simulate_payload)) {
    throw std::runtime_error(
        "header_format=fpga_tiles requires source=network, assemble_by_arrival=false, "
        "capture_latency=false, stem_header_size=64, payload_size=8192 and "
        "tile_duplicate_prefix_to_simulate_payload=false");
  }
  if (cfg.fpga_tile_headers && cfg.expected_tile_ids.empty()) {
    throw std::runtime_error(
        "header_format=fpga_tiles requires explicit expected_tile_ids for each receiver");
  }
  if (cfg.stem_header_size != stem::STEM_HEADER_SIZE &&
      !(cfg.assemble_by_arrival && cfg.stem_header_size == 0)) {
    throw std::runtime_error(
        "stem_rx.stem_header_size must be 64, or 0 with assemble_by_arrival=true");
  }
  if (static_cast<uint32_t>(cfg.header_size) + cfg.stem_header_size > 65535u) {
    throw std::runtime_error("stem_rx combined header size exceeds 65535 bytes");
  }
  if (cfg.assemble_by_arrival && (cfg.capture_latency || cfg.synthetic_source)) {
    throw std::runtime_error(
        "assemble_by_arrival is a network diagnostic and requires "
        "capture_latency=false and source=network");
  }
  if (cfg.frames_per_tensor == 0) {
    throw std::runtime_error("stem_rx.frames_per_tensor must be > 0");
  }
  if (cfg.protect_gather_inputs() &&
      cfg.frames_per_tensor > stem::FRAMES_PER_WRAP) {
    throw std::runtime_error(
        "arrival-order/FPGA frames_per_tensor must be in [1, 128]");
  }
  if (!cfg.fpga_tile_headers && (cfg.expected_source_mask & 0xffu) == 0) {
    throw std::runtime_error(
        "stem_rx.expected_source_mask must enable at least one source");
  }
  if (cfg.hds && cfg.gpu_header_extract) {
    throw std::runtime_error(
        "stem_rx.hds=true and stem_rx.gpu_header_extract=true are mutually "
        "exclusive; HDS already keeps headers CPU-readable");
  }
  if (cfg.synthetic_source) {
    cfg.synthetic.validate();
    if (cfg.hds || !cfg.gpu_header_extract || cfg.capture_latency ||
        cfg.header_size != stem::L4_HEADER_SIZE ||
        cfg.effective_payload_size() != cfg.synthetic.layout.payload_bytes()) {
      throw std::runtime_error(
          "synthetic packets require hds=false, gpu_header_extract=true, "
          "capture_latency=false, header_size=42, and payload_size matching "
          "tile_duplicate_prefix_to_simulate_payload (7680 or 8192)");
    }
  }
#ifndef STEM_DAQIRI_HAVE_HDF5
  if (!cfg.writer.noop) {
    throw std::runtime_error(
        "writer.noop=false requires HDF5 support; rebuild with "
        "STEM_DAQIRI_REQUIRE_HDF5=ON or set writer.noop=true");
  }
#endif
}

YAML::Node receiver_override_node(const YAML::Node& root,
                                  const YAML::Node& stem_rx,
                                  const std::string& key) {
  const bool has_nested = stem_rx && static_cast<bool>(stem_rx[key]);
  const bool has_top_level = static_cast<bool>(root[key]);
  if (has_nested && has_top_level) {
    throw std::runtime_error("receiver override '" + key +
                             "' is ambiguous: use either top-level " + key +
                             " or stem_rx." + key + ", not both");
  }
  if (has_top_level) { return root[key]; }
  if (has_nested) { return stem_rx[key]; }
  return YAML::Node{};
}

// Top-level YAML
//   sensor_remap: {map: none | <name>, file: <tables json>}
// `file` (generated by scripts/make_receiver_remap.py) holds maps.<name>.{col,
// vflip,hash}. map "none" (default) leaves the native gather order. The state
// and every burst file carry the active name/hash plus the names in the file.
struct SensorRemapSelection {
  std::shared_ptr<const stem::SensorRemap> remap;  // null = none
  std::string description_json = "{\"name\":\"none\",\"enabled\":false}";
};

SensorRemapSelection load_sensor_remap(const YAML::Node& root) {
  SensorRemapSelection out;
  const auto node = root["sensor_remap"];
  if (!node) { return out; }
  const std::string name = node["map"].as<std::string>("none");
  const std::string file = node["file"].as<std::string>("");
  std::vector<std::string> available;
  YAML::Node maps;
  if (!file.empty()) {
    try {
      const YAML::Node doc = YAML::LoadFile(file);
      if (!doc["maps"] || !doc["maps"].IsMap()) { throw std::runtime_error("no 'maps' table in the file"); }
      maps = doc["maps"];
      if (maps) {
        for (const auto& entry : maps) { available.push_back(entry.first.as<std::string>()); }
      }
    } catch (const std::exception& e) {
      if (name != "none") {
        throw std::runtime_error("sensor_remap.file " + file + ": " + e.what());
      }
    }
  }
  const auto escape = [](const std::string& text) {
    std::string out;
    for (char c : text) {
      if (c == '"' || c == '\\') { out += '\\'; }
      out += (static_cast<unsigned char>(c) < 0x20) ? ' ' : c;
    }
    return out;
  };
  std::ostringstream names;
  names << "[";
  for (size_t i = 0; i < available.size(); ++i) {
    names << (i ? "," : "") << "\"" << escape(available[i]) << "\"";
  }
  names << "]";
  if (name == "none" || name.empty()) {
    out.description_json = "{\"name\":\"none\",\"enabled\":false,\"available\":" +
                           names.str() + "}";
    return out;
  }
  if (!maps || !maps[name]) {
    throw std::runtime_error("sensor_remap.map '" + name + "' not found in " +
                             (file.empty() ? std::string("(no sensor_remap.file)") : file));
  }
  auto remap = std::make_shared<stem::SensorRemap>();
  remap->name = name;
  remap->description = maps[name]["description"].as<std::string>("");
  for (uint32_t v : maps[name]["col"].as<std::vector<uint32_t>>()) {
    if (v >= stem::FRAME_WIDTH) {
      throw std::runtime_error("sensor_remap '" + name + "': column index out of range");
    }
    remap->col.push_back(static_cast<uint16_t>(v));
  }
  remap->vflip.assign(stem::FRAME_WIDTH, 0);
  for (uint32_t c : maps[name]["vflip"].as<std::vector<uint32_t>>()) {
    if (c >= stem::FRAME_WIDTH) {
      throw std::runtime_error("sensor_remap '" + name + "': vflip column out of range");
    }
    remap->vflip[c] = 1;
  }
  remap->validate();
  remap->hash = stem::SensorRemap::compute_hash(remap->col, remap->vflip);
  char hash_hex[17];
  std::snprintf(hash_hex, sizeof(hash_hex), "%016llx",
                static_cast<unsigned long long>(remap->hash));
  const std::string expected = maps[name]["hash"].as<std::string>("");
  if (!expected.empty() && expected != hash_hex) {
    throw std::runtime_error("sensor_remap '" + name + "': hash mismatch (file " +
                             expected + ", computed " + hash_hex + ")");
  }
  std::ostringstream json;
  json << "{\"name\":\"" << escape(name) << "\",\"enabled\":true,\"hash\":\"" << hash_hex
       << "\",\"vflip_columns\":"
       << std::count(remap->vflip.begin(), remap->vflip.end(), uint8_t{1})
       << ",\"available\":" << names.str() << "}";
  out.description_json = json.str();
  out.remap = std::move(remap);
  return out;
}

std::vector<StemRxConfig> parse_stem_rx_cfgs(const YAML::Node& root) {
  if (!root["stem_rx"]) {
    throw std::runtime_error("config missing top-level 'stem_rx' block");
  }

  const auto stem_rx = root["stem_rx"];
  const int num_receivers =
      root["num_receivers"].as<int>(stem_rx["num_receivers"].as<int>(1));
  if (num_receivers < 1) {
    throw std::runtime_error("num_receivers must be >= 1");
  }

  StemRxConfig base;
  base.synthetic_source = root["source"].as<std::string>("network") == "synthetic";
  if (base.synthetic_source) {
    if (num_receivers > 8) {
      throw std::runtime_error("synthetic num_receivers must be in [1, 8]");
    }
    base.gpu_header_extract = true;
    base.tile_duplicate_prefix_to_simulate_payload = false;
    const auto node = root["synthetic"];
    if (node) {
      if (node["mode"].as<std::string>("packet") != "packet") {
        throw std::runtime_error("synthetic.mode currently supports only 'packet'");
      }
      const auto rate_mode = node["rate_mode"].as<std::string>("limited");
      if (rate_mode != "limited" && rate_mode != "maximum") {
        throw std::runtime_error("synthetic.rate_mode must be limited or maximum");
      }
      base.synthetic.maximum_rate = rate_mode == "maximum";
      base.synthetic.target_gbps = node["target_gbps_per_receiver"].as<double>(100.0);
      base.synthetic.duration_seconds = node["duration_seconds"].as<double>(30.0);
      base.synthetic.packets_per_burst = node["packets_per_burst"].as<uint32_t>(16384);
      base.synthetic.buckets_per_receiver = node["buckets_per_receiver"].as<uint64_t>(0);
      base.synthetic.gpu_device = node["gpu_device"].as<uint32_t>(0);
      base.synthetic.validate_output = node["validate_output"].as<bool>(false);
      base.synthetic.report_interval_seconds = node["report_interval_seconds"].as<double>(1.0);
      const auto pattern = node["payload_pattern"].as<std::string>("ramp");
      if (pattern == "ramp") {
        base.synthetic.layout.pattern = stem::SyntheticPattern::kRamp;
      } else if (pattern == "walking_dot") {
        base.synthetic.layout.pattern = stem::SyntheticPattern::kWalkingDot;
      } else if (pattern == "spectrum") {
        base.synthetic.layout.pattern = stem::SyntheticPattern::kSpectrum;
        base.synthetic_spectrum = parse_synthetic_spectrum_cfg(node["spectrum"]);
        if (base.synthetic.validate_output) {
          throw std::runtime_error(
              "synthetic.validate_output checks fixed patterns; disable it for payload_pattern spectrum");
        }
      } else {
        throw std::runtime_error("synthetic.payload_pattern must be ramp, walking_dot or spectrum");
      }
    }
  }
  base.writer = parse_writer_cfg(root);
  base.processor = parse_processor_cfg(root, stem_rx);
  apply_stem_rx_node(base, stem_rx);
  const SensorRemapSelection remap_selection = load_sensor_remap(root);
  base.sensor_remap = remap_selection.remap;
  // NOT published here: this function also parses the PENDING config at `restart`, while the process still runs the old tables.
  base.sensor_remap_description_json = remap_selection.description_json;
  if (base.synthetic_source && base.synthetic.validate_output && remap_selection.remap) {
    throw std::runtime_error(
        "synthetic.validate_output compares the native tile layout and cannot be combined with sensor_remap.map != none");
  }

  if (base.synthetic_source) {
    std::vector<StemRxConfig> synthetic_cfgs;
    for (int i = 0; i < num_receivers; ++i) {
      StemRxConfig cfg = base;
      cfg.receiver_id = static_cast<uint32_t>(i);
      cfg.interface_name = "synthetic_rx" + std::to_string(i);
      const auto overrides = receiver_override_node(
          root, stem_rx, "receiver" + std::to_string(i));
      apply_stem_rx_node(cfg, overrides);
      if (overrides) {
        cfg.synthetic.target_gbps = overrides["target_gbps"].as<double>(cfg.synthetic.target_gbps);
      }
      cfg.synthetic.frames_per_tensor = cfg.frames_per_tensor;
      cfg.synthetic.layout.source_mask = cfg.expected_source_mask;
      cfg.synthetic.layout.legacy_payload = cfg.tile_duplicate_prefix_to_simulate_payload;
      cfg.synthetic.layout.receiver = cfg.receiver_id;
      if (!stem_rx["payload_size"] && (!overrides || !overrides["payload_size"])) {
        cfg.payload_size = cfg.synthetic.layout.payload_bytes();
      }
      cfg.total_time_to_recv_s = cfg.synthetic.duration_seconds;
      validate_stem_rx_cfg(cfg);
      synthetic_cfgs.push_back(std::move(cfg));
    }
    return synthetic_cfgs;
  }

  std::vector<StemRxConfig> cfgs;
  cfgs.reserve(static_cast<size_t>(num_receivers));
  YAML::Node single_receiver0 =
      receiver_override_node(root, stem_rx, "receiver0");
  if (num_receivers == 1 && !single_receiver0) {
    base.receiver_id = 0;
    validate_stem_rx_cfg(base);
    cfgs.push_back(std::move(base));
    return cfgs;
  }
  if (num_receivers == 1) {
    apply_stem_rx_node(base, single_receiver0);
    base.receiver_id = 0;
    validate_stem_rx_cfg(base);
    cfgs.push_back(std::move(base));
    return cfgs;
  }

  for (int i = 0; i < num_receivers; ++i) {
    const std::string key = "receiver" + std::to_string(i);
    YAML::Node receiver_node = receiver_override_node(root, stem_rx, key);
    if (!receiver_node) {
      throw std::runtime_error("num_receivers requires top-level " + key +
                               " or stem_rx." + key);
    }
    StemRxConfig cfg = base;
    apply_stem_rx_node(cfg, receiver_node);
    cfg.receiver_id = static_cast<uint32_t>(i);
    validate_stem_rx_cfg(cfg);
    if (!cfgs.empty() && cfg.sample_encoding != cfgs.front().sample_encoding) {
      throw std::runtime_error(
          "shared processing/output requires the same sample_encoding for all receivers");
    }
    if (!cfgs.empty() && cfg.frame_row_flips() != cfgs.front().frame_row_flips()) {
      throw std::runtime_error(
          "shared processing/calibration requires the same header-derived row layout for all receivers");
    }
    cfgs.push_back(std::move(cfg));
  }
  return cfgs;
}

ReplayerConfig parse_replayer_cfg(const YAML::Node& root) {
  if (!root["replayer"]) {
    throw std::runtime_error(
        "source: hdf5 requires a top-level 'replayer' block");
  }
  ReplayerConfig cfg;
  const auto rp = root["replayer"];
  cfg.filepath = rp["filepath"].as<std::string>(cfg.filepath);
  cfg.dataset_name = rp["dataset_name"].as<std::string>(cfg.dataset_name);
  cfg.repeat = rp["repeat"].as<bool>(cfg.repeat);
  cfg.count = rp["count"].as<uint64_t>(cfg.count);
  cfg.start_frame = rp["start_frame"].as<uint64_t>(cfg.start_frame);
  cfg.frames_per_tensor =
      rp["frames_per_tensor"].as<uint32_t>(cfg.frames_per_tensor);
  if (cfg.filepath.empty()) {
    throw std::runtime_error("replayer.filepath must not be empty");
  }
  if (cfg.frames_per_tensor == 0) {
    throw std::runtime_error("replayer.frames_per_tensor must be > 0");
  }
  if (cfg.repeat) {
    throw std::runtime_error(
        "DAQIRI HDF5 replay is finite; set "
        "replayer.repeat=false for parity runs");
  }
  return cfg;
}

// ---------------------------------------------------------------------------
// Signal handling.
// ---------------------------------------------------------------------------
volatile std::sig_atomic_t g_stop_requested = 0;
void on_sigint(int) { g_stop_requested = 1; }

// ---------------------------------------------------------------------------
// Burst lifetime wrapper. A daqiri burst holds N packets; the daqiri pool
// reclaims those packets only when we call free_all_packets_and_burst_rx.
// We extend that lifetime by reference-counting through std::shared_ptr,
// which lets a PacketEntry from "this burst" survive into the next batch
// without leaking and without an explicit refcount field.
// ---------------------------------------------------------------------------
struct BurstHolder {
  daqiri::BurstParams* burst = nullptr;
  explicit BurstHolder(daqiri::BurstParams* b) : burst(b) {}
  BurstHolder(const BurstHolder&) = delete;
  BurstHolder& operator=(const BurstHolder&) = delete;
  ~BurstHolder() {
    if (burst != nullptr) { daqiri::free_all_packets_and_burst_rx(burst); }
  }
};

struct PacketEntry {
  uint8_t* packet_ptr = nullptr;
  uint64_t abs_frame = 0;
  int16_t global_row = -1;
  uint16_t tile_index = 0;
  uint16_t row_number = 0;
  uint16_t source_id = 0xFFFF;
  std::shared_ptr<void> holder;  // DAQIRI burst or immutable synthetic pool.
};

struct OutputSlot {
  uint8_t* gpu_u16 = nullptr;
  float* gpu_float = nullptr;
  float* gpu_reduced = nullptr;
  float* gpu_batch_mean = nullptr;
  float* gpu_blr_baseline = nullptr;
  cudaEvent_t ready = nullptr;
  std::atomic<bool> leased{false};
  uint64_t batch_index = 0;
  uint32_t frames = 0;
  void* output_ptr = nullptr;
  stem::SampleType output_type = stem::SampleType::kUint16;
  stem::FrameRowFlips row_flips;
  uint32_t output_rank = 3;
  uint32_t output_frames = 0;
  uint32_t output_height = 0;
  uint32_t output_width = 0;
};

struct Hdf5FrameData {
  std::vector<float> pixels;
  uint32_t height = 0;
  uint32_t width = 0;
  std::string dataset_path;
  std::optional<stem::FrameRowFlips> row_flips;
};

std::string normalize_hdf5_dataset_path(const std::string& dataset_path) {
  if (dataset_path.empty()) { return "/processed"; }
  return dataset_path.front() == '/' ? dataset_path : "/" + dataset_path;
}

#ifdef STEM_DAQIRI_HAVE_HDF5
std::optional<stem::FrameRowFlips> read_frame_row_flips(
    const H5::DataSet& dataset) {
  const bool has_top = dataset.attrExists("flip_top_imaging_rows");
  const bool has_bottom = dataset.attrExists("flip_bottom_reference_rows");
  const bool has_version = dataset.attrExists("detector_row_layout_version");
  if (!has_top && !has_bottom && !has_version) { return std::nullopt; }
  if (!has_top || !has_bottom) {
    throw std::runtime_error("HDF5 row orientation needs both flip attributes");
  }
  const auto integer_attribute = [&](const char* name) {
    auto attribute = dataset.openAttribute(name);
    if (attribute.getSpace().getSimpleExtentNpoints() != 1) {
      throw std::runtime_error("HDF5 row layout attribute must be scalar");
    }
    const auto type = attribute.getDataType().getClass();
    if (type != H5T_INTEGER && type != H5T_ENUM) {
      throw std::runtime_error("HDF5 row layout attribute must be integer or boolean");
    }
    int64_t value = 0;
    attribute.read(H5::PredType::NATIVE_INT64, &value);
    return value;
  };
  const auto flag = [&](const char* name) {
    const auto value = integer_attribute(name);
    if (value < 0 || value > 1) {
      throw std::runtime_error("HDF5 row flip attribute must be 0 or 1");
    }
    return value != 0;
  };
  const auto version = has_version
      ? integer_attribute("detector_row_layout_version") : 1;
  if (version < 1 || version > stem::DETECTOR_ROW_LAYOUT_VERSION) {
    throw std::runtime_error("unsupported HDF5 detector_row_layout_version");
  }
  return stem::FrameRowFlips{flag("flip_top_imaging_rows"),
                            flag("flip_bottom_reference_rows"),
                            static_cast<uint32_t>(version)};
}

Hdf5FrameData read_single_frame_float_dataset(const std::string& file_path,
                                              const std::string& dataset_path) {
  const std::string normalized_path = normalize_hdf5_dataset_path(dataset_path);
  H5::H5File file(file_path, H5F_ACC_RDONLY);
  H5::DataSet dataset = file.openDataSet(normalized_path);
  H5::DataSpace dataspace = dataset.getSpace();

  const int rank = dataspace.getSimpleExtentNdims();
  std::vector<hsize_t> dims(static_cast<size_t>(rank));
  dataspace.getSimpleExtentDims(dims.data());

  Hdf5FrameData frame;
  frame.dataset_path = normalized_path;
  frame.row_flips = read_frame_row_flips(dataset);
  if (rank == 2) {
    frame.height = static_cast<uint32_t>(dims[0]);
    frame.width = static_cast<uint32_t>(dims[1]);
  } else if (rank == 3 && dims[0] == 1) {
    frame.height = static_cast<uint32_t>(dims[1]);
    frame.width = static_cast<uint32_t>(dims[2]);
  } else {
    throw std::runtime_error(
        "HDF5 correction dataset must have shape [H,W] or [1,H,W]");
  }

  const size_t num_pixels =
      static_cast<size_t>(frame.height) * static_cast<size_t>(frame.width);
  frame.pixels.resize(num_pixels);
  dataset.read(frame.pixels.data(), H5::PredType::NATIVE_FLOAT);
  return frame;
}
#endif

class AsyncFrameSink {
 public:
  explicit AsyncFrameSink(const WriterConfig& cfg) : cfg_(cfg) {
    if (cfg_.noop) { return; }
#ifndef STEM_DAQIRI_HAVE_HDF5
    std::fprintf(stderr,
                 "writer.noop=false requested, but stem_daqiri_rx was built "
                 "without HDF5 support; sink output will be dropped\n");
    errors_++;
    return;
#else
    try {
      file_ = std::make_unique<H5::H5File>(cfg_.filepath, H5F_ACC_TRUNC);
    } catch (const H5::Exception& e) {
      std::fprintf(stderr, "HDF5 open failed for %s: %s\n",
                   cfg_.filepath.c_str(), e.getCDetailMsg());
      errors_++;
      return;
    }
#endif
    active_ = true;
    worker_ = std::thread(&AsyncFrameSink::run, this);
  }

  ~AsyncFrameSink() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    if (worker_.joinable()) { worker_.join(); }
  }

  AsyncFrameSink(const AsyncFrameSink&) = delete;
  AsyncFrameSink& operator=(const AsyncFrameSink&) = delete;

  bool enabled() const { return !cfg_.noop && active_; }

  void enqueue(OutputSlot* slot) {
    if (cfg_.noop || !active_) {
      slot->leased.store(false, std::memory_order_release);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      queue_.push(slot);
      queued_++;
    }
    cv_.notify_one();
  }

  uint64_t queued() const { return queued_.load(); }
  uint64_t written() const { return written_.load(); }
  uint64_t errors() const { return errors_.load(); }

 private:
  void run() {
    for (;;) {
      OutputSlot* slot = nullptr;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_ && queue_.empty()) { return; }
        slot = queue_.front();
        queue_.pop();
      }

      try {
        STEM_CUDA_TRY(cudaEventSynchronize(slot->ready));
        write_slot(slot);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "AsyncFrameSink worker failed: %s\n", e.what());
        errors_++;
      }
      slot->leased.store(false, std::memory_order_release);
    }
  }

  void write_slot(OutputSlot* slot) {
    const uint32_t batch_frames =
        slot->output_rank == 2 ? 1 : slot->output_frames;
    const size_t elem_size = stem::sample_type_bytes(slot->output_type);
    const size_t elems = static_cast<size_t>(batch_frames) *
                         slot->output_height * slot->output_width;
    const size_t bytes = elems * elem_size;
    if (host_buffer_.size() < bytes) { host_buffer_.resize(bytes); }

    STEM_CUDA_TRY(cudaMemcpy(host_buffer_.data(), slot->output_ptr, bytes,
                             cudaMemcpyDeviceToHost));

#ifdef STEM_DAQIRI_HAVE_HDF5
    if (!file_) {
      errors_++;
      return;
    }
    try {
      const H5::DataType h5_type =
          slot->output_type == stem::SampleType::kFloat32
              ? H5::PredType::NATIVE_FLOAT
              : slot->output_type == stem::SampleType::kInt16
                    ? H5::PredType::NATIVE_INT16 : H5::PredType::NATIVE_UINT16;
      if (!dataset_) {
        hsize_t dims[3] = {batch_frames, slot->output_height,
                           slot->output_width};
        hsize_t max_dims[3] = {H5S_UNLIMITED, slot->output_height,
                               slot->output_width};
        H5::DataSpace filespace(3, dims, max_dims);
        H5::DSetCreatPropList prop;
        hsize_t chunk_dims[3] = {1, slot->output_height, slot->output_width};
        prop.setChunk(3, chunk_dims);
        dataset_ = std::make_unique<H5::DataSet>(
            file_->createDataSet(cfg_.dataset_name, h5_type, filespace, prop));
        dataset_type_ = slot->output_type;
        dataset_row_flips_ = slot->row_flips;
        const H5::DataSpace scalar(H5S_SCALAR);
        for (const auto& flag : {
                 std::make_pair("flip_top_imaging_rows", uint32_t(slot->row_flips.flip_top_imaging_rows)),
                 std::make_pair("flip_bottom_reference_rows", uint32_t(slot->row_flips.flip_bottom_reference_rows)),
                 std::make_pair("detector_row_layout_version", slot->row_flips.layout_version)}) {
          auto attribute = dataset_->createAttribute(flag.first,
              H5::PredType::NATIVE_UINT32, scalar);
          const uint32_t value = flag.second;
          attribute.write(H5::PredType::NATIVE_UINT32, &value);
        }
        dataset_height_ = slot->output_height;
        dataset_width_ = slot->output_width;
        current_frames_ = batch_frames;
      } else {
        if (dataset_type_ != slot->output_type ||
            dataset_row_flips_ != slot->row_flips ||
            dataset_height_ != slot->output_height ||
            dataset_width_ != slot->output_width) {
          std::fprintf(
              stderr, "HDF5 write shape/type changed after dataset creation\n");
          errors_++;
          return;
        }
        current_frames_ += batch_frames;
        hsize_t dims[3] = {current_frames_, dataset_height_, dataset_width_};
        dataset_->extend(dims);
      }

      H5::DataSpace filespace(dataset_->getSpace());
      hsize_t offset[3] = {current_frames_ - batch_frames, 0, 0};
      hsize_t count[3] = {batch_frames, slot->output_height,
                          slot->output_width};
      filespace.selectHyperslab(H5S_SELECT_SET, count, offset);
      H5::DataSpace memspace(3, count);
      dataset_->write(host_buffer_.data(), h5_type, memspace, filespace);
      written_++;
    } catch (const H5::Exception& e) {
      std::fprintf(stderr, "HDF5 write failed: %s\n", e.getCDetailMsg());
      errors_++;
    }
#else
    (void)slot;
    errors_++;
#endif
  }

  WriterConfig cfg_;

  std::thread worker_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::queue<OutputSlot*> queue_;
  bool stopping_ = false;
  bool active_ = false;
  std::atomic<uint64_t> queued_{0};
  std::atomic<uint64_t> written_{0};
  std::atomic<uint64_t> errors_{0};
  std::vector<uint8_t> host_buffer_;

#ifdef STEM_DAQIRI_HAVE_HDF5
  std::unique_ptr<H5::H5File> file_;
  std::unique_ptr<H5::DataSet> dataset_;
  hsize_t current_frames_ = 0;
  stem::SampleType dataset_type_ = stem::SampleType::kUint16;
  stem::FrameRowFlips dataset_row_flips_;
  hsize_t dataset_height_ = 0;
  hsize_t dataset_width_ = 0;
#endif
};

class FramePipeline {
 public:
  FramePipeline(const ProcessorConfig& processor, const WriterConfig& writer,
                const stem::BurstWriterConfig& burst_writer,
                const stem::ThinnedStreamConfig& thinned_stream,
                uint32_t height, uint32_t width, uint32_t frames_per_bucket,
                uint32_t receiver_count,
                stem::SampleType raw_input_type = stem::SampleType::kUint16,
                stem::FrameRowFlips row_flips = {},
                std::string active_remap_name = "none",
                const stem::CountedOutputConfig& counting = {})
      : processor_(processor),
        height_(height),
        width_(width),
        raw_input_type_(raw_input_type),
        row_flips_(row_flips),
        active_remap_name_(std::move(active_remap_name)),
        sink_(writer),
        burst_writer_(burst_writer, height, width, frames_per_bucket,
                      receiver_count, raw_input_type),
        thinned_stream_(thinned_stream, height, width, frames_per_bucket,
                        receiver_count),
        counted_output_(counting, height, width, frames_per_bucket,
                        receiver_count, processor.blr_zlp_width) {
    if (height_ == 0 || width_ == 0) {
      throw std::runtime_error(
          "FramePipeline requires non-zero frame dimensions");
    }
    if (row_flips_.enabled() && height_ != stem::FRAME_HEIGHT) {
      throw std::runtime_error("detector row flips require 1024-row frames");
    }
    if (processor_.apply_dynamic_half_column_mask &&
        (processor_.dynamic_mask_median_window_pixels == 0 ||
         processor_.dynamic_mask_median_window_pixels > 129 ||
         processor_.dynamic_mask_median_window_pixels % 2 == 0)) {
      throw std::runtime_error(
          "processor.dynamic_mask_median_window_pixels must be odd and in "
          "[1, 129]");
    }
    if (processor_.apply_dynamic_half_column_mask &&
        processor_.dynamic_mask_threshold_offset < 0.0f) {
      throw std::runtime_error(
          "processor.dynamic_mask_threshold_offset must be non-negative");
    }
    if ((processor_.apply_blr_correction || processor_.always_float ||
         processor_.apply_dynamic_half_column_mask) &&
        height_ % 2 != 0) {
      throw std::runtime_error(
          "BLR correction and half-column masking require even frame height");
    }
    if (processor_.apply_blr_correction || processor_.always_float) {  // BLR can be switched on at runtime in float mode
      if (processor_.blr_rows == 0 ||
          height_ < 2 * (processor_.blr_rows + processor_.blr_edge_skip_rows)) {
        throw std::runtime_error(
            "processor.blr_rows (+ blr_edge_skip_rows) must be positive and "
            "fit in both frame halves");
      }
      if (processor_.blr_zlp_group_columns == 0 ||
          processor_.blr_core_group_columns == 0 ||
          processor_.blr_zlp_width > width_ ||
          processor_.blr_zlp_width % processor_.blr_zlp_group_columns != 0 ||
          (width_ - processor_.blr_zlp_width) %
                  processor_.blr_core_group_columns !=
              0) {
        throw std::runtime_error(
            "frame width is incompatible with configured BLR regions");
      }
    }
    if (processor_.apply_dynamic_half_column_mask &&
        2 * processor_.dynamic_mask_excluded_edge_rows >= height_) {
      throw std::runtime_error(
          "processor.dynamic_mask_excluded_edge_rows leaves no imaging pixels");
    }
    subtract_dark_rt_.store(processor_.subtract_dark_frame);
    apply_blr_rt_.store(processor_.apply_blr_correction);
    try {
      load_correction_inputs();
      if (processor_.always_float && gpu_dark_frame_ == nullptr) {
        // No dark yet: an all-zero one, so the dark flag can be switched on at runtime (subtracting zeros = identity).
        const uint64_t dark_values = static_cast<uint64_t>(height_) * width_;
        STEM_CUDA_TRY(cudaMalloc(&gpu_dark_frame_, dark_values * sizeof(float)));
        STEM_CUDA_TRY(cudaMemset(gpu_dark_frame_, 0, dark_values * sizeof(float)));
      }
      dark_active_.store(gpu_dark_frame_);
      if (gpu_dark_frame_ != nullptr && processor_.subtract_dark_frame && !processor_.dark_frame_path.empty()) {
        dark_path_loaded_ = processor_.dark_frame_path;
        dark_loaded_unix_.store(static_cast<int64_t>(std::time(nullptr)));
      }
    } catch (...) {
      // A mismatching mask can fail after the dark frame was allocated.
      // Constructor failure does not invoke this class's destructor.
      if (gpu_dark_frame_) { cudaFree(gpu_dark_frame_); }
      if (gpu_valid_mask_) { cudaFree(gpu_valid_mask_); }
      throw;
    }
    publish_processing_description();
  }

  ~FramePipeline() {
    if (gpu_dark_frame_) { cudaFree(gpu_dark_frame_); }
    if (gpu_dark_alt_) { cudaFree(gpu_dark_alt_); }
    if (gpu_valid_mask_) { cudaFree(gpu_valid_mask_); }
  }

  FramePipeline(const FramePipeline&) = delete;
  FramePipeline& operator=(const FramePipeline&) = delete;

  bool produces_float() const {
    return processor_produces_float(processor_);
  }

  void allocate_slot_buffers(OutputSlot* slot, uint32_t max_frames) const {
    const uint64_t frame_pixels = static_cast<uint64_t>(height_) * width_;
    const uint64_t full_values =
        static_cast<uint64_t>(max_frames) * frame_pixels;
    if (raw_input_type_ == stem::SampleType::kFloat32 || produces_float()) {
      STEM_CUDA_TRY(cudaMalloc(&slot->gpu_float, full_values * sizeof(float)));
    }
    if (!processor_.noop) {
      STEM_CUDA_TRY(
          cudaMalloc(&slot->gpu_reduced, frame_pixels * sizeof(float)));
    }
    if (processor_.apply_dynamic_half_column_mask) {
      STEM_CUDA_TRY(
          cudaMalloc(&slot->gpu_batch_mean, frame_pixels * sizeof(float)));
    }
    if (processor_.apply_blr_correction || processor_.always_float) {
      const uint32_t blr_bins =
          processor_.blr_zlp_width / processor_.blr_zlp_group_columns +
          (width_ - processor_.blr_zlp_width) /
              processor_.blr_core_group_columns;
      const uint64_t baseline_values =
          static_cast<uint64_t>(max_frames) * 2 * blr_bins;
      STEM_CUDA_TRY(cudaMalloc(&slot->gpu_blr_baseline,
                               baseline_values * sizeof(float)));
    }
  }

  void process_slot(OutputSlot* slot, const stem::BatchMetadata& metadata,
                    cudaStream_t stream) {
    const uint32_t frames = metadata.frames;
    if (frames == 0) { return; }

    // Runtime flags / dark are read ONCE per bucket so every kernel of this bucket sees the same configuration. The shared lock is
    // held until all kernels of this bucket are ENQUEUED, so load_dark (exclusive lock + device sync) can never free/overwrite a
    // dark buffer whose pointer was read but whose kernels are not launched yet.
    std::shared_lock<std::shared_mutex> dark_guard(dark_rw_);
    float* const dark_ptr = dark_active_.load();
    const bool sub_dark = subtract_dark_rt_.load() && dark_ptr != nullptr;
    const bool blr = apply_blr_rt_.load() && slot->gpu_blr_baseline != nullptr;

    auto burst_reservation = burst_writer_.reserve(metadata);
    auto thinned_reservation = thinned_stream_.reserve(metadata);
    // Cumulative accumulation runs on EVERY bucket at the thinned stage; the
    // published products only snapshot it.
    const auto accumulation =
        thinned_stream_.begin_accumulation(metadata, thinned_reservation, stream);
    const void* original_input =
        raw_input_type_ == stem::SampleType::kFloat32
            ? static_cast<const void*>(slot->gpu_float)
            : static_cast<const void*>(slot->gpu_u16);

    const auto emit_thinned = [&](stem::ProcessingStage stage,
                                  const void* input, stem::SampleType input_type,
                                  bool subtract_dark,
                                  bool apply_threshold) {
      const bool publish_here =
          thinned_reservation && thinned_reservation->stage == stage;
      const bool accumulate_here =
          accumulation.active && accumulation.stage == stage;
      if (!publish_here && !accumulate_here) { return; }
      const uint32_t representative_index =
          publish_here ? thinned_reservation->representative_frame_index : 0;
      const stem::ThresholdConfig threshold =
          publish_here ? thinned_reservation->threshold : accumulation.threshold;
      stem::visit_samples(input, input_type, [&](const auto* typed_input) {
        stem::stem_extract_representative_and_sum(
            typed_input,
            subtract_dark ? dark_ptr : nullptr,
            publish_here && thinned_reservation->include_representative_frame
                ? thinned_reservation->representative_device
                : nullptr,
            publish_here && thinned_reservation->include_bucket_sum
                ? thinned_reservation->sum_device
                : nullptr,
            frames, height_, width_,
            representative_index, subtract_dark, apply_threshold,
            processor_.blr_zlp_width, threshold.zlp, threshold.core_loss,
            stream,
            accumulate_here ? accumulation.accumulator : nullptr,
            accumulate_here && publish_here &&
                    thinned_reservation->include_cumulative
                ? thinned_reservation->cumulative_device
                : nullptr);
      });
      if (publish_here) {
        thinned_stream_.submit(*thinned_reservation, stream);
      }
    };

    const auto emit_burst_copy = [&](stem::ProcessingStage stage,
                                     const void* input, stem::SampleType input_type) {
      if (!burst_reservation || burst_reservation->stage != stage) { return; }
      burst_writer_.submit_copy(*burst_reservation, input, input_type, stream);
    };

    emit_burst_copy(stem::ProcessingStage::kRaw, original_input, raw_input_type_);
    emit_thinned(stem::ProcessingStage::kRaw, original_input, raw_input_type_,
                 false, false);
    if (lookback_) { lookback_->submit(original_input, metadata, stream); }

    if (burst_reservation &&
        burst_reservation->stage == stem::ProcessingStage::kDarkSubtracted) {
      stem::visit_samples(original_input, raw_input_type_, [&](const auto* input) {
        stem::stem_correct_with_blr_and_mean(
            input, dark_ptr, nullptr,
            static_cast<float*>(burst_reservation->device_ptr), nullptr, frames,
            height_, width_, processor_.blr_zlp_width,
            processor_.blr_zlp_group_columns,
            processor_.blr_core_group_columns, true, false, false, stream);
      });
      burst_writer_.submit_direct(*burst_reservation, stream);
    }
    emit_thinned(stem::ProcessingStage::kDarkSubtracted, original_input,
                 raw_input_type_, true, false);

    if (produces_float()) {
      const float* dark = sub_dark ? dark_ptr : nullptr;
      if (blr) {
        stem::visit_samples(original_input, raw_input_type_, [&](const auto* input) {
          stem::stem_compute_blr_baseline(
              input, dark, slot->gpu_blr_baseline, frames, height_,
              width_, processor_.blr_rows, processor_.blr_edge_skip_rows,
              processor_.blr_zlp_width,
              processor_.blr_zlp_group_columns,
              processor_.blr_core_group_columns,
              sub_dark, stream);
        });
      }

      stem::visit_samples(original_input, raw_input_type_, [&](const auto* input) {
        stem::stem_correct_with_blr_and_mean(
            input, dark,
            blr ? slot->gpu_blr_baseline : nullptr,
            slot->gpu_float,
            processor_.apply_dynamic_half_column_mask ? slot->gpu_batch_mean
                                                      : nullptr,
            frames, height_, width_, processor_.blr_zlp_width,
            processor_.blr_zlp_group_columns,
            processor_.blr_core_group_columns,
            sub_dark, blr,
            processor_.apply_dynamic_half_column_mask, stream);
      });

      emit_burst_copy(stem::ProcessingStage::kDarkBlr, slot->gpu_float,
                      stem::SampleType::kFloat32);
      emit_thinned(stem::ProcessingStage::kDarkBlr, slot->gpu_float,
                   stem::SampleType::kFloat32,
                   false, false);

      if (processor_.apply_dynamic_half_column_mask) {
        stem::stem_apply_dynamic_and_valid_pixel_mask_float(
            slot->gpu_float, slot->gpu_batch_mean,
            processor_.apply_valid_pixel_mask ? gpu_valid_mask_ : nullptr,
            frames, height_, width_,
            processor_.dynamic_mask_median_window_pixels,
            processor_.dynamic_mask_threshold_ratio,
            processor_.dynamic_mask_threshold_offset,
            processor_.dynamic_mask_excluded_edge_rows, true,
            processor_.dynamic_mask_two_sided,
            processor_.apply_valid_pixel_mask, stream);
      } else if (processor_.apply_valid_pixel_mask) {
        stem::stem_apply_valid_pixel_mask_float(
            slot->gpu_float, gpu_valid_mask_, frames, height_, width_, stream);
      }

      emit_burst_copy(stem::ProcessingStage::kCorrected, slot->gpu_float,
                      stem::SampleType::kFloat32);
      emit_thinned(stem::ProcessingStage::kCorrected, slot->gpu_float,
                   stem::SampleType::kFloat32,
                   false, false);

      if (burst_reservation &&
          burst_reservation->stage == stem::ProcessingStage::kThresholded) {
        stem::stem_threshold_frames_float(
            slot->gpu_float,
            static_cast<float*>(burst_reservation->device_ptr), frames, height_,
            width_, processor_.blr_zlp_width,
            burst_reservation->threshold.zlp,
            burst_reservation->threshold.core_loss, stream);
        burst_writer_.submit_direct(*burst_reservation, stream);
      }
      emit_thinned(stem::ProcessingStage::kThresholded, slot->gpu_float,
                   stem::SampleType::kFloat32,
                   false, true);

      if (!processor_.noop) {
        stem::stem_sum_frames_float_to_frame(slot->gpu_float, slot->gpu_reduced,
                                             frames, height_, width_, stream);
        slot->output_ptr = slot->gpu_reduced;
        slot->output_rank = 2;
        slot->output_frames = 1;
      } else {
        slot->output_ptr = slot->gpu_float;
        slot->output_rank = 3;
        slot->output_frames = frames;
      }
      slot->output_type = stem::SampleType::kFloat32;
      // Same frames as the `corrected` stage.
      counted_output_.submit(slot->gpu_float, stem::SampleType::kFloat32, metadata, stream);
    } else {
      counted_output_.submit(original_input, raw_input_type_, metadata, stream);
      slot->output_ptr = const_cast<void*>(original_input);
      slot->output_type = raw_input_type_;
      slot->output_rank = 3;
      slot->output_frames = frames;
    }

    slot->frames = frames;
    slot->row_flips = row_flips_;
    slot->output_height = height_;
    slot->output_width = width_;
  }

  void enqueue(OutputSlot* slot) { sink_.enqueue(slot); }

  uint64_t queued() const { return sink_.queued(); }
  uint64_t written() const { return sink_.written(); }
  uint64_t errors() const {
    // A diagnostic viewer must never be able to fail acquisition. ZeroMQ
    // send failures remain visible in thinned-stream statistics, while only
    // durable-output failures affect the process exit status.
    return sink_.errors() + burst_writer_.stats().errors + counted_output_.state().errors;
  }
  void drain_auxiliary() {
    burst_writer_.drain();
    thinned_stream_.drain();
    counted_output_.drain();
    if (lookback_) { lookback_->finish(); }
  }
  // The look-back recorder reads raw uint16 buckets and assumes one producer.
  void attach_lookback(std::unique_ptr<stem::LookbackTap> tap) {
    if (raw_input_type_ != stem::SampleType::kUint16) {
      throw std::runtime_error("lookback needs uint16 raw samples");
    }
    lookback_ = std::move(tap);
  }
  stem::CountedOutput& counted_output() { return counted_output_; }
  stem::CountedOutputState counting_state() const { return counted_output_.state(); }
  stem::BurstWriterStats burst_stats() const { return burst_writer_.stats(); }
  stem::ThinnedStreamStats thinned_stats() const {
    return thinned_stream_.stats();
  }
  stem::BurstRuntimeState burst_runtime_state() const {
    return burst_writer_.runtime_state();
  }
  stem::ThinnedRuntimeState thinned_runtime_state() const {
    return thinned_stream_.runtime_state();
  }
  void configure_burst(const stem::BurstRuntimeConfig& config) {
    burst_writer_.configure(config);
  }

  // ---- runtime dark / BLR (needs processor.always_float) ----
  struct ProcessorState {
    bool always_float = false;
    bool subtract_dark = false;
    bool apply_blr = false;
    bool dark_loaded = false;   // a real dark (file) is in use; false = all zeros
    std::string dark_path;
    int64_t dark_loaded_unix = 0;
    std::string dark_remap_warning;  // the dark was taken with another sensor map than the one in use ("" = fine / unknown)
  };
  ProcessorState processor_state() const {
    ProcessorState state;
    state.always_float = processor_.always_float;
    state.subtract_dark = subtract_dark_rt_.load();
    state.apply_blr = apply_blr_rt_.load();
    std::lock_guard<std::mutex> lock(dark_mu_);
    state.dark_path = dark_path_loaded_;
    state.dark_loaded = !dark_path_loaded_.empty();
    state.dark_loaded_unix = dark_loaded_unix_.load();
    state.dark_remap_warning = dark_remap_warning_;
    return state;
  }

  // One-line JSON of the dark / BLR state, written as the "processing_state" attribute of every burst file and into the thinned metadata.
  void publish_processing_description() const {
    const auto s = processor_state();
    std::ostringstream json;
    json << "{\"subtract_dark_frame\":" << (s.subtract_dark ? "true" : "false")
         << ",\"apply_blr_correction\":" << (s.apply_blr ? "true" : "false")
         << ",\"always_float\":" << (s.always_float ? "true" : "false")
         << ",\"dark_loaded\":" << (s.dark_loaded ? "true" : "false")
         << ",\"dark_path\":\"";
    for (char c : s.dark_path) {
      if (c == '"' || c == '\\') { json << '\\'; }
      json << (static_cast<unsigned char>(c) < 0x20 ? ' ' : c);
    }
    json << "\",\"dark_loaded_unix\":" << s.dark_loaded_unix << "}";
    stem::set_processing_state_description(json.str());
  }
  void set_processor_flags(bool subtract_dark, bool apply_blr) {
    if (!processor_.always_float) {
      throw std::runtime_error(
          "runtime dark/BLR switching needs processor.always_float=true (start-up setting); stage it and restart");
    }
    subtract_dark_rt_.store(subtract_dark);
    apply_blr_rt_.store(apply_blr);
    publish_processing_description();
  }
  // Load a dark frame from an HDF5 file while running. Double buffered: the new dark is copied into the buffer that is not in
  // use and then published atomically, so no bucket ever sees a half-written dark.
  void load_dark(const std::string& path, const std::string& dataset, bool force = false) {
    if (!processor_.always_float) {
      throw std::runtime_error(
          "runtime dark loading needs processor.always_float=true (start-up setting); stage it and restart");
    }
    if (processor_.apply_valid_pixel_mask) {
      throw std::runtime_error(
          "the valid-pixel mask is read from the dark file at start-up: change the dark with a restart (or switch the mask off)");
    }
#ifndef STEM_DAQIRI_HAVE_HDF5
    (void)path; (void)dataset; (void)force;
    throw std::runtime_error("loading a dark needs HDF5 support, which this build lacks");
#else
    H5::Exception::dontPrint();
    Hdf5FrameData dark;
    try {
      std::lock_guard<std::mutex> hdf5(stem::hdf5_mutex());
      dark = read_single_frame_float_dataset(path, dataset);
    } catch (const H5::Exception& e) {
      throw std::runtime_error(std::string("cannot read the dark frame ") + path + ":" + dataset + ": " + e.getCDetailMsg());
    }
    validate_correction_shape(dark, "dark frame");
    check_dark_remap(path, dataset, !force);  // throws unless force when the dark was taken with another sensor map
    {
    // Exclusive: no bucket is between "read the dark pointer" and "kernels enqueued" while the buffers are swapped.
    std::unique_lock<std::shared_mutex> exclusive(dark_rw_);
    std::lock_guard<std::mutex> lock(dark_mu_);
    const uint64_t pixels = static_cast<uint64_t>(height_) * width_;
    if (gpu_dark_alt_ == nullptr) { STEM_CUDA_TRY(cudaMalloc(&gpu_dark_alt_, pixels * sizeof(float))); }
    // Kernels already enqueued may still read either buffer: wait for them (assumes no persistent GPU kernel runs in this process).
    STEM_CUDA_TRY(cudaDeviceSynchronize());
    STEM_CUDA_TRY(cudaMemcpy(gpu_dark_alt_, dark.pixels.data(), pixels * sizeof(float), cudaMemcpyHostToDevice));
    std::swap(gpu_dark_frame_, gpu_dark_alt_);
    dark_active_.store(gpu_dark_frame_);
    dark_path_loaded_ = path;
    dark_loaded_unix_.store(static_cast<int64_t>(std::time(nullptr)));
    std::cout << "loaded dark frame at runtime " << path << ":" << dark.dataset_path << "\n";
    }  // locks released
    publish_processing_description();
#endif
  }

  // Sensor map the dark was taken with (dark_meta_json attribute written by scripts/dark/take_dark_from_bursts.py), "" if unknown.
  // Mismatch with the map in use: runtime load = error (unless forced); start-up = warning in the log and in the state.
  void check_dark_remap(const std::string& path, const std::string& dataset, bool throw_on_mismatch) {
#ifdef STEM_DAQIRI_HAVE_HDF5
    std::string dark_map;
    try {
      std::lock_guard<std::mutex> hdf5(stem::hdf5_mutex());
      H5::H5File file(path, H5F_ACC_RDONLY);
      H5::DataSet ds = file.openDataSet(normalize_hdf5_dataset_path(dataset));
      if (ds.attrExists("dark_meta_json")) {
        H5::Attribute attribute = ds.openAttribute("dark_meta_json");
        std::string text;
        attribute.read(attribute.getStrType(), text);
        const YAML::Node meta = YAML::Load(text);
        if (meta && meta["sensor_remap"] && meta["sensor_remap"].IsMap()) {
          dark_map = meta["sensor_remap"]["name"].as<std::string>("none");
        }
      }
    } catch (const std::exception&) {
      return;  // unreadable metadata: no check (the file itself is validated elsewhere)
    } catch (const H5::Exception&) {
      return;
    }
    if (dark_map.empty() || dark_map == active_remap_name_) {
      dark_remap_warning_.clear();
      return;
    }
    const std::string text = "the dark was taken with sensor map '" + dark_map + "' but this receiver uses '" +
                             active_remap_name_ + "': pixel order differs, retake the dark";
    if (throw_on_mismatch) { throw std::runtime_error(text + " (send \"force\": true to load it anyway)"); }
    dark_remap_warning_ = text;
    std::cerr << "WARNING: " << text << "\n";
#else
    (void)path; (void)dataset; (void)throw_on_mismatch;
#endif
  }
  void arm_burst(uint64_t capture_index_base = 0) {
    burst_writer_.arm(capture_index_base);
  }
  void disarm_burst(bool abort_capture) {
    burst_writer_.disarm(abort_capture);
  }
  void configure_thinned(const stem::ThinnedRuntimeConfig& config) {
    thinned_stream_.configure(config);
  }
  uint64_t restart_accumulation() {
    return thinned_stream_.restart_accumulation();
  }
  uint64_t accumulation_epoch() const {
    return thinned_stream_.accumulation_epoch();
  }

 private:
  void validate_correction_shape(const Hdf5FrameData& frame,
                                 const std::string& label) const {
    if (frame.height != height_ || frame.width != width_) {
      throw std::runtime_error(label +
                               " shape does not match incoming frame shape");
    }
    if (!frame.row_flips && row_flips_.enabled()) {
      throw std::runtime_error(label +
          " has no row-orientation metadata; rebuild from oriented raw frames "
          "or use scripts/conversion/flip_detector_rows.py");
    }
    if (frame.row_flips && *frame.row_flips != row_flips_) {
      throw std::runtime_error(label +
          " row orientation does not match the incoming frames (including layout version); "
          "rebuild the calibration or convert it with flip_detector_rows.py --to-native-layout");
    }
  }

  void load_correction_inputs() {
    // float mode: "subtract dark" with an empty dark path = the zero dark (what a runtime switch-on without a loaded dark means)
    const bool zero_dark = processor_.always_float && processor_.dark_frame_path.empty();
    const bool needs_hdf5 =
        (processor_.subtract_dark_frame && !zero_dark) || processor_.apply_valid_pixel_mask;
    if (!needs_hdf5) { return; }
    if (processor_.dark_frame_path.empty()) {
      throw std::runtime_error(
          "processor dark/mask correction requires dark_frame_path");
    }

#ifndef STEM_DAQIRI_HAVE_HDF5
    throw std::runtime_error(
        "processor requested HDF5 correction inputs, but stem_daqiri_rx "
        "was built without HDF5 support");
#else
    H5::Exception::dontPrint();
    const uint64_t frame_pixels = static_cast<uint64_t>(height_) * width_;
    try {
      if (processor_.subtract_dark_frame && !zero_dark) {
        Hdf5FrameData dark = read_single_frame_float_dataset(
            processor_.dark_frame_path, processor_.dark_frame_dataset);
        check_dark_remap(processor_.dark_frame_path, processor_.dark_frame_dataset, false);
        validate_correction_shape(dark, "dark frame");
        STEM_CUDA_TRY(
            cudaMalloc(&gpu_dark_frame_, frame_pixels * sizeof(float)));
        STEM_CUDA_TRY(cudaMemcpy(gpu_dark_frame_, dark.pixels.data(),
                                 dark.pixels.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));
        std::cout << "loaded dark frame " << processor_.dark_frame_path << ":"
                  << dark.dataset_path << " shape " << dark.height << "x"
                  << dark.width << "\n";
      }
      if (processor_.apply_valid_pixel_mask) {
        Hdf5FrameData mask = read_single_frame_float_dataset(
            processor_.dark_frame_path, processor_.valid_pixel_mask_dataset);
        validate_correction_shape(mask, "valid pixel mask");
        // NOT remapped: it comes from the dark file, which was built from receiver-order (already remapped) bursts.
        STEM_CUDA_TRY(
            cudaMalloc(&gpu_valid_mask_, frame_pixels * sizeof(float)));
        STEM_CUDA_TRY(cudaMemcpy(gpu_valid_mask_, mask.pixels.data(),
                                 mask.pixels.size() * sizeof(float),
                                 cudaMemcpyHostToDevice));
        std::cout << "loaded valid pixel mask " << processor_.dark_frame_path
                  << ":" << mask.dataset_path << " shape " << mask.height << "x"
                  << mask.width << "\n";
      }
    } catch (const H5::Exception& e) {
      throw std::runtime_error(
          std::string("failed to load HDF5 correction input: ") +
          e.getCDetailMsg());
    }
#endif
  }

  ProcessorConfig processor_;
  uint32_t height_ = 0;
  uint32_t width_ = 0;
  stem::SampleType raw_input_type_ = stem::SampleType::kUint16;
  stem::FrameRowFlips row_flips_;
  std::string active_remap_name_ = "none";   // sensor map the frames of this process are in (dark compatibility check)
  float* gpu_dark_frame_ = nullptr;      // buffer holding the active dark (swapped with gpu_dark_alt_ on a runtime load)
  float* gpu_dark_alt_ = nullptr;
  std::atomic<float*> dark_active_{nullptr};
  std::atomic<bool> subtract_dark_rt_{false};
  std::atomic<bool> apply_blr_rt_{false};
  mutable std::mutex dark_mu_;
  mutable std::shared_mutex dark_rw_;
  std::string dark_path_loaded_;         // file of the dark in use ("" = zeros / none)
  std::string dark_remap_warning_;
  std::atomic<int64_t> dark_loaded_unix_{0};
  float* gpu_valid_mask_ = nullptr;
  AsyncFrameSink sink_;
  stem::BurstWriter burst_writer_;
  stem::ThinnedStreamPublisher thinned_stream_;
  stem::CountedOutput counted_output_;
  std::unique_ptr<stem::LookbackTap> lookback_;
};

std::string control_json_escape(const std::string& value) {
  std::ostringstream output;
  for (const unsigned char character : value) {
    switch (character) {
      case '\\': output << "\\\\"; break;
      case '"': output << "\\\""; break;
      case '\n': output << "\\n"; break;
      case '\r': output << "\\r"; break;
      case '\t': output << "\\t"; break;
      default:
        if (character < 0x20) {
          char escaped[7];
          std::snprintf(escaped, sizeof(escaped), "\\u%04x", character);
          output << escaped;
        } else {
          output << character;
        }
    }
  }
  return output.str();
}

bool scalar_is_number(const std::string& value) {
  if (value.empty()) { return false; }
  char* end = nullptr;
  std::strtod(value.c_str(), &end);
  return end != value.c_str() && end != nullptr && *end == '\0';
}

std::string yaml_node_to_json(const YAML::Node& node) {
  if (!node || node.IsNull()) { return "null"; }
  if (node.IsMap()) {
    std::ostringstream output;
    output << "{";
    bool first = true;
    for (const auto& entry : node) {
      if (!first) { output << ","; }
      first = false;
      const std::string key = entry.first.as<std::string>();
      output << "\"" << control_json_escape(key) << "\":"
             << (key == "password" ? "\"[REDACTED]\"" : yaml_node_to_json(entry.second));
    }
    output << "}";
    return output.str();
  }
  if (node.IsSequence()) {
    std::ostringstream output;
    output << "[";
    for (size_t index = 0; index < node.size(); ++index) {
      if (index != 0) { output << ","; }
      output << yaml_node_to_json(node[index]);
    }
    output << "]";
    return output.str();
  }
  const std::string scalar = node.as<std::string>();
  if (scalar == "true" || scalar == "false" || scalar == "null" ||
      scalar_is_number(scalar)) {
    return scalar;
  }
  return "\"" + control_json_escape(scalar) + "\"";
}

void merge_yaml_nodes(YAML::Node target, const YAML::Node& update) {
  if (!update || !update.IsMap()) {
    throw std::runtime_error("restart updates must be a JSON object");
  }
  for (const auto& entry : update) {
    const std::string key = entry.first.as<std::string>();
    if (entry.second.IsMap() && target[key] && target[key].IsMap()) {
      merge_yaml_nodes(target[key], entry.second);
    } else {
      target[key] = YAML::Clone(entry.second);
    }
  }
}

class RuntimeController {
 public:
  RuntimeController(YAML::Node root, stem::ControlServerConfig control,
                    std::shared_ptr<FramePipeline> pipeline,
                    std::atomic<bool>& stop,
                    std::atomic<bool>& restart_requested)
      : effective_root_(YAML::Clone(root)),
        pending_root_(YAML::Clone(root)),
        control_(std::move(control)),
        pipeline_(std::move(pipeline)),
        stop_(stop),
        restart_requested_(restart_requested) {}

  std::string handle(const std::string& request_text) {
    try {
      const YAML::Node request = YAML::Load(request_text);
      if (!request || !request.IsMap()) {
        throw std::runtime_error("control request must be a JSON object");
      }
      const std::string command =
          request["command"].as<std::string>(std::string("get_state"));
      std::lock_guard<std::mutex> lock(mu_);
      if (command == "get_state") { return state_json(true); }
      if (command == "set_runtime") {
        apply_runtime(request);
        return state_json(true);
      }
      if (command == "stage_restart") {
        if (!request["updates"]) {
          throw std::runtime_error("stage_restart requires updates");
        }
        merge_yaml_nodes(pending_root_, request["updates"]);
        pending_restart_ = true;
        return state_json(true);
      }
      if (command == "discard_restart") {
        pending_root_ = YAML::Clone(effective_root_);
        pending_restart_ = false;
        return state_json(true);
      }
      if (command == "restart") {
        write_restart_config();
        restart_requested_.store(true);
        stop_.store(true);
        return state_json(true, "restart accepted");
      }
      if (command == "shutdown") {
        stop_.store(true);
        return state_json(true, "shutdown accepted");
      }
      throw std::runtime_error("unknown control command: " + command);
    } catch (const std::exception& error) {
      return std::string("{\"ok\":false,\"error\":\"") +
             control_json_escape(error.what()) + "\"}";
    }
  }

 private:
  void apply_runtime(const YAML::Node& request) {
    std::function<void()> deferred_processor_apply;  // flags being switched OFF are applied after the stage blocks
    // Runtime dark / BLR (processor.always_float): {"processor": {"subtract_dark_frame": b, "apply_blr_correction": b,
    // "dark_frame_path": p, "dark_frame_dataset": d, "force": b}}. Everything is validated BEFORE anything changes, against the stages
    // this same request selects, so one request can load a dark, switch the flags AND select dark_blr, or select raw AND switch the flags
    // off. A flag cannot be switched off while the burst writer / live view will still use a stage that needs it. Flags that are being
    // switched OFF are applied last (after the stage blocks), flags switched ON first.
    if (request["processor"]) {
      const auto node = request["processor"];
      const auto state = pipeline_->processor_state();
      const bool want_dark = node["subtract_dark_frame"].as<bool>(state.subtract_dark);
      const bool want_blr = node["apply_blr_correction"].as<bool>(state.apply_blr);
      const bool changes_dark_or_flags = want_dark != state.subtract_dark || want_blr != state.apply_blr || node["dark_frame_path"];
      ProcessorConfig wanted = parse_processor_cfg(effective_root_, YAML::Node());
      wanted.subtract_dark_frame = want_dark;
      wanted.apply_blr_correction = want_blr;
      const auto burst_state = pipeline_->burst_runtime_state();
      const auto thinned_state = pipeline_->thinned_runtime_state();
      if (changes_dark_or_flags && burst_state.capability_enabled && (burst_state.armed || burst_state.busy)) {
        throw std::runtime_error(
            "dark/BLR settings cannot change while the burst writer is armed or writing (a capture would mix settings): disarm it first");
      }
      if (changes_dark_or_flags && pipeline_->counting_state().recording) {
        throw std::runtime_error(
            "dark/BLR settings cannot change during a counted recording: stop it first");
      }
      const auto target_stage = [&](const char* key, stem::ProcessingStage current) {
        return request[key] && request[key]["processing_stage"]
                   ? stem::parse_processing_stage(request[key]["processing_stage"].as<std::string>())
                   : current;
      };
      if (burst_state.capability_enabled) {
        validate_processing_stage(target_stage("burst_writer", burst_state.config.stage), wanted,
                                  burst_state.config.threshold, "burst_writer");
      }
      if (thinned_state.capability_enabled) {
        validate_processing_stage(target_stage("thinned_stream", thinned_state.config.stage), wanted,
                                  thinned_state.config.threshold, "thinned_stream");
      }
      std::string dark_path, dark_dataset;
      if (node["dark_frame_path"]) {
        dark_path = node["dark_frame_path"].as<std::string>();
        dark_dataset = node["dark_frame_dataset"].as<std::string>(wanted.dark_frame_dataset);
        // throws (nothing changed) if the file is unusable, was taken with another sensor map (unless "force"), or the valid-pixel mask is on
        pipeline_->load_dark(dark_path, dark_dataset, node["force"].as<bool>(false));
      }
      const auto apply_flags = [this, want_dark, want_blr, dark_path, dark_dataset]() {
        pipeline_->set_processor_flags(want_dark, want_blr);
        const bool dark_is_loaded = pipeline_->processor_state().dark_loaded;
        for (auto* root : {&effective_root_, &pending_root_}) {
          (*root)["processor"]["subtract_dark_frame"] = want_dark;
          (*root)["processor"]["apply_blr_correction"] = want_blr;
          if (!dark_path.empty()) {
            (*root)["processor"]["dark_frame_path"] = dark_path;
            (*root)["processor"]["dark_frame_dataset"] = dark_dataset;
          } else if (!dark_is_loaded) {
            // No real dark was ever loaded: the running dark is all zeros. Persist exactly that (an empty path = the zero dark at the
            // next start), not a stale path from the YAML that a restart would then start subtracting for real.
            (*root)["processor"]["dark_frame_path"] = "";
          }
        }
      };
      const bool turning_off = (state.subtract_dark && !want_dark) || (state.apply_blr && !want_blr);
      if (turning_off) {
        deferred_processor_apply = apply_flags;
      } else {
        apply_flags();
      }
    }
    if (request["thinned_stream"]) {
      auto state = pipeline_->thinned_runtime_state();
      auto value = state.config;
      const auto node = request["thinned_stream"];
      value.publishing =
          node["publishing"].as<bool>(value.publishing);
      value.stage = stem::parse_processing_stage(
          node["processing_stage"].as<std::string>(
              stem::processing_stage_name(value.stage)));
      value.topic_prefix =
          node["topic_prefix"].as<std::string>(value.topic_prefix);
      value.total_refresh_hz =
          node["total_refresh_hz"].as<double>(value.total_refresh_hz);
      value.representative_frame_index =
          node["representative_frame_index"].as<uint32_t>(
              value.representative_frame_index);
      value.include_representative_frame =
          node["include_representative_frame"].as<bool>(
              value.include_representative_frame);
      value.include_bucket_sum =
          node["include_bucket_sum"].as<bool>(value.include_bucket_sum);
      value.include_cumulative =
          node["include_cumulative"].as<bool>(value.include_cumulative);
      if (node["threshold"]) {
        value.threshold.zlp =
            node["threshold"]["zlp"].as<float>(value.threshold.zlp);
        value.threshold.core_loss = node["threshold"]["core_loss"].as<float>(
            value.threshold.core_loss);
      }
      const ProcessorConfig processor =
          parse_processor_cfg(effective_root_, YAML::Node());
      validate_processing_stage(value.stage, processor, value.threshold,
                                "thinned_stream");
      pipeline_->configure_thinned(value);
      write_thinned_runtime(effective_root_, value);
      write_thinned_runtime(pending_root_, value);
      // {"thinned_stream": {"accumulation": {"action": "restart"}}} starts a
      // new cumulative sum on every receiver WITHOUT restarting the process.
      if (node["accumulation"]) {
        const std::string action =
            node["accumulation"]["action"].as<std::string>(std::string());
        if (action == "restart") {
          pipeline_->restart_accumulation();
        } else {
          throw std::runtime_error("accumulation action must be restart");
        }
      }
    }

    if (request["burst_writer"]) {
      auto state = pipeline_->burst_runtime_state();
      auto value = state.config;
      const auto node = request["burst_writer"];
      const std::string action =
          node["action"].as<std::string>(std::string());
      bool has_configuration = false;
      const auto update = [&](const char* key) {
        if (node[key]) { has_configuration = true; }
      };
      update("processing_stage");
      update("filepath_template");
      update("dataset_name");
      update("buckets_per_capture");
      update("capture_count");
      update("rearm_after_write");
      update("strict_complete");
      update("threshold");
      value.stage = stem::parse_processing_stage(
          node["processing_stage"].as<std::string>(
              stem::processing_stage_name(value.stage)));
      value.filepath_template = node["filepath_template"].as<std::string>(
          value.filepath_template);
      value.dataset_name =
          node["dataset_name"].as<std::string>(value.dataset_name);
      value.buckets_per_capture =
          node["buckets_per_capture"].as<uint32_t>(
              value.buckets_per_capture);
      value.capture_count =
          node["capture_count"].as<uint64_t>(value.capture_count);
      value.rearm_after_write =
          node["rearm_after_write"].as<bool>(value.rearm_after_write);
      value.strict_complete =
          node["strict_complete"].as<bool>(value.strict_complete);
      if (node["threshold"]) {
        value.threshold.zlp =
            node["threshold"]["zlp"].as<float>(value.threshold.zlp);
        value.threshold.core_loss = node["threshold"]["core_loss"].as<float>(
            value.threshold.core_loss);
      }
      if (has_configuration) {
        const ProcessorConfig processor =
            parse_processor_cfg(effective_root_, YAML::Node());
        validate_processing_stage(value.stage, processor, value.threshold,
                                  "burst_writer");
        pipeline_->configure_burst(value);
        write_burst_runtime(effective_root_, value);
        write_burst_runtime(pending_root_, value);
      }
      if (action == "arm") {
        pipeline_->arm_burst(node["capture_index_base"].as<uint64_t>(0));
      } else if (action == "disarm") {
        pipeline_->disarm_burst(false);
      } else if (action == "abort") {
        pipeline_->disarm_burst(true);
      } else if (!action.empty()) {
        throw std::runtime_error("burst action must be arm, disarm, or abort");
      }
      const auto updated = pipeline_->burst_runtime_state();
      effective_root_["burst_writer"]["start_armed"] = updated.armed;
      pending_root_["burst_writer"]["start_armed"] = updated.armed;
    }
    if (request["counting"]) { apply_counting_request(request["counting"]); }
    if (deferred_processor_apply) { deferred_processor_apply(); }
  }

  // {"counting": {"action": "start" | "stop", "low": 22, "high": 400, ...}}. Settings change only while
  // nothing is being recorded or written; a request with settings and "start" applies the settings first.
  // Whether it is recording is never saved: a restarted receiver does not start recording by itself.
  void apply_counting_request(const YAML::Node& node) {
    auto& counting = pipeline_->counted_output();
    const std::string action = node["action"].as<std::string>(std::string());
    if (!action.empty() && action != "start" && action != "stop") {
      throw std::runtime_error("counting action must be start or stop");
    }
    if (node.size() > (node["action"] ? 1u : 0u)) {
      static const std::set<std::string> known = {
          "action", "method", "low", "high", "zlp_low", "zlp_high", "excluded_edge_rows", "format",
          "filepath_template", "max_frames", "scan_shape", "frames_per_position", "select",
          "cluster_low", "pristine_max_size", "pristine_max_length", "centroid", "cluster", "patch"};
      for (const auto& entry : node) {
        const std::string key = entry.first.as<std::string>();
        if (known.count(key) == 0) {
          throw std::runtime_error("counting." + key + " cannot change at run time");
        }
      }
      auto value = counting.state().config;
      apply_counting_node(value, node);
      counting.configure(value);
      for (auto* root : {&effective_root_, &pending_root_}) {
        for (const auto& entry : node) {
          const std::string key = entry.first.as<std::string>();
          if (key != "action") { (*root)["counting"][key] = YAML::Clone(entry.second); }
        }
      }
    }
    if (action == "start") { counting.start(); }
    if (action == "stop") { counting.stop(); }
    for (auto* root : {&effective_root_, &pending_root_}) {
      if ((*root)["counting"]) { (*root)["counting"]["start_recording"] = false; }
    }
  }

  static void write_thinned_runtime(YAML::Node root,
                                    const stem::ThinnedRuntimeConfig& value) {
    auto node = root["thinned_stream"];
    node["start_publishing"] = value.publishing;
    node["processing_stage"] = stem::processing_stage_name(value.stage);
    node["topic_prefix"] = value.topic_prefix;
    node["total_refresh_hz"] = value.total_refresh_hz;
    node["representative_frame_index"] =
        value.representative_frame_index;
    node["include_representative_frame"] =
        value.include_representative_frame;
    node["include_bucket_sum"] = value.include_bucket_sum;
    node["include_cumulative"] = value.include_cumulative;
    node["threshold"]["zlp"] = value.threshold.zlp;
    node["threshold"]["core_loss"] = value.threshold.core_loss;
  }

  static void write_burst_runtime(YAML::Node root,
                                  const stem::BurstRuntimeConfig& value) {
    auto node = root["burst_writer"];
    node["start_armed"] = value.armed;
    node["processing_stage"] = stem::processing_stage_name(value.stage);
    node["filepath_template"] = value.filepath_template;
    node["dataset_name"] = value.dataset_name;
    node["buckets_per_capture"] = value.buckets_per_capture;
    node["capture_count"] = value.capture_count;
    node["rearm_after_write"] = value.rearm_after_write;
    node["strict_complete"] = value.strict_complete;
    node["threshold"]["zlp"] = value.threshold.zlp;
    node["threshold"]["core_loss"] = value.threshold.core_loss;
  }

  void write_restart_config() {
    const std::string source = pending_root_["source"].as<std::string>(
        std::string("network"));
    if (source != "network" && source != "synthetic") {
      throw std::runtime_error(
          "live control restart supports source=network or synthetic");
    }
    const auto receiver_configs = parse_stem_rx_cfgs(pending_root_);
    const auto burst = parse_burst_writer_cfg(pending_root_);
    const auto thinned = parse_thinned_stream_cfg(pending_root_);
    validate_auxiliary_outputs(receiver_configs.front().processor,
                               receiver_configs.front().writer, burst,
                               thinned);
    const auto counting = parse_counting_cfg(pending_root_);
    validate_counting(counting, receiver_configs.front().writer);
    for (const auto& receiver : receiver_configs) {
      if ((burst.enabled || thinned.enabled || counting.enabled) &&
          receiver.frames_per_tensor !=
              receiver_configs.front().frames_per_tensor) {
        throw std::runtime_error(
            "auxiliary outputs require equal frames_per_tensor for all "
            "receivers");
      }
    }
    const auto staged_control = parse_control_cfg(pending_root_);
    if (!staged_control.enabled || staged_control.endpoint.empty()) {
      throw std::runtime_error(
          "restart configuration must retain an enabled control endpoint");
    }

    const std::filesystem::path path(control_.runtime_config_path);
    if (path.has_parent_path()) {
      std::filesystem::create_directories(path.parent_path());
    }
    const std::filesystem::path temporary =
        path.string() + ".tmp";
    YAML::Emitter output;
    output << pending_root_;
    std::ofstream file(temporary);
    if (!file) {
      throw std::runtime_error("cannot create restart config " +
                               temporary.string());
    }
    file << "%YAML 1.2\n---\n" << output.c_str() << "\n";
    file.close();
    if (!file) {
      throw std::runtime_error("failed writing restart config " +
                               temporary.string());
    }
    std::filesystem::rename(temporary, path);
  }

  std::string processor_state_json() const {
    const auto s = pipeline_->processor_state();
    std::ostringstream json;
    json << "{\"always_float\":" << (s.always_float ? "true" : "false")
         << ",\"runtime_switchable\":" << (s.always_float ? "true" : "false")
         << ",\"subtract_dark_frame\":" << (s.subtract_dark ? "true" : "false")
         << ",\"apply_blr_correction\":" << (s.apply_blr ? "true" : "false")
         << ",\"dark_loaded\":" << (s.dark_loaded ? "true" : "false")
         << ",\"dark_path\":\"" << control_json_escape(s.dark_path) << "\""
         << ",\"dark_loaded_unix\":" << s.dark_loaded_unix
         << ",\"dark_remap_warning\":\"" << control_json_escape(s.dark_remap_warning) << "\"}";
    return json.str();
  }

  std::string counting_state_json() const {
    const auto s = pipeline_->counting_state();
    const auto& t = s.config.thresholds;
    std::ostringstream json;
    json.precision(12);
    json << "{\"capability_enabled\":" << (s.capability_enabled ? "true" : "false")
         << ",\"recording\":" << (s.recording ? "true" : "false")
         << ",\"busy\":" << (s.busy ? "true" : "false")
         << ",\"method\":\"" << stem::counting_method_name(t.method) << "\""
         << ",\"low\":" << t.low << ",\"high\":" << t.high
         << ",\"zlp_low\":" << t.zlp_low << ",\"zlp_high\":" << t.zlp_high
         << ",\"excluded_edge_rows\":" << t.excluded_edge_rows
         << ",\"select\":\"" << stem::counting_selection_name(t.select) << "\""
         << ",\"cluster_low\":" << t.cluster_low
         << ",\"pristine_max_size\":" << t.pristine_max_size
         << ",\"pristine_max_length\":" << t.pristine_max_length
         << ",\"centroid\":" << (s.config.centroid ? "true" : "false")
         << ",\"cluster\":" << (s.config.cluster ? "true" : "false")
         << ",\"patch\":" << s.config.patch
         << ",\"bytes_per_event\":" << s.bytes_per_event
         << ",\"max_events_per_frame\":" << s.max_events_per_frame
         << ",\"format\":\"" << stem::counted_format_name(s.config.format) << "\""
         << ",\"filepath_template\":\"" << control_json_escape(s.config.filepath_template) << "\""
         << ",\"max_frames\":" << s.config.max_frames
         << ",\"scan_shape\":[";
    if (s.config.scan_rows > 0) { json << s.config.scan_rows << "," << s.config.scan_columns; }
    json << "],\"frames_per_position\":" << s.config.frames_per_position
         << ",\"current_file\":\"" << control_json_escape(s.current_file) << "\""
         << ",\"last_error\":\"" << control_json_escape(s.last_error) << "\""
         << ",\"stats\":{\"frames\":" << s.frames << ",\"events\":" << s.events
         << ",\"last_events_per_frame\":" << s.last_events_per_frame
         << ",\"buckets_dropped\":" << s.buckets_dropped
         << ",\"frames_overflowed\":" << s.frames_overflowed
         << ",\"incomplete_buckets\":" << s.incomplete_buckets
         << ",\"host_buffer_bytes\":" << s.host_buffer_bytes
         << ",\"files_written\":" << s.files_written
         << ",\"errors\":" << s.errors << "}}";
    return json.str();
  }

  std::string state_json(bool ok, const std::string& message = {}) const {
    const auto burst = pipeline_->burst_runtime_state();
    const auto thinned = pipeline_->thinned_runtime_state();
    const auto burst_stats = pipeline_->burst_stats();
    const auto thinned_stats = pipeline_->thinned_stats();
    std::ostringstream json;
    json << "{\"ok\":" << (ok ? "true" : "false")
         << ",\"schema\":\"stem.control.v1\""
         << ",\"message\":\"" << control_json_escape(message) << "\""
         << ",\"acquisition\":{\"running\":"
         << (!stop_.load() ? "true" : "false")
         << ",\"restart_pending\":"
         << (pending_restart_ ? "true" : "false")
         << ",\"restart_requested\":"
         << (restart_requested_.load() ? "true" : "false") << "}"
         << ",\"burst_writer\":{\"capability_enabled\":"
         << (burst.capability_enabled ? "true" : "false")
         << ",\"armed\":" << (burst.armed ? "true" : "false")
         << ",\"busy\":" << (burst.busy ? "true" : "false")
         << ",\"output_float32\":"
         << (burst.output_float32 ? "true" : "false")
         << ",\"output_dtype\":\""
         << stem::sample_type_name(burst.output_type) << "\""
         << ",\"capacity_buckets\":" << burst.capacity_buckets
         << ",\"processing_stage\":\""
         << stem::processing_stage_name(burst.config.stage) << "\""
         << ",\"filepath_template\":\""
         << control_json_escape(burst.config.filepath_template) << "\""
         << ",\"dataset_name\":\""
         << control_json_escape(burst.config.dataset_name) << "\""
         << ",\"buckets_per_capture\":"
         << burst.config.buckets_per_capture
         << ",\"capture_count\":" << burst.config.capture_count
         << ",\"next_capture_number\":" << burst.next_capture_number
         << ",\"rearm_after_write\":"
         << (burst.config.rearm_after_write ? "true" : "false")
         << ",\"strict_complete\":"
         << (burst.config.strict_complete ? "true" : "false")
         << ",\"threshold\":{\"zlp\":" << burst.config.threshold.zlp
         << ",\"core_loss\":" << burst.config.threshold.core_loss << "}"
         << ",\"stats\":{\"captures_started\":"
         << burst_stats.captures_started
         << ",\"captures_written\":" << burst_stats.captures_written
         << ",\"buckets_captured\":" << burst_stats.buckets_captured
         << ",\"buckets_skipped_busy\":"
         << burst_stats.buckets_skipped_busy
         << ",\"rejected_incomplete\":"
         << burst_stats.buckets_rejected_incomplete
         << ",\"aborted\":" << burst_stats.aborted_captures
         << ",\"errors\":" << burst_stats.errors << "}}"
         << ",\"thinned_stream\":{\"capability_enabled\":"
         << (thinned.capability_enabled ? "true" : "false")
         << ",\"publishing\":"
         << (thinned.config.publishing ? "true" : "false")
         << ",\"endpoint\":\"" << control_json_escape(thinned.endpoint)
         << "\",\"queue_depth\":" << thinned.queue_depth
         << ",\"processing_stage\":\""
         << stem::processing_stage_name(thinned.config.stage) << "\""
         << ",\"topic_prefix\":\""
         << control_json_escape(thinned.config.topic_prefix) << "\""
         << ",\"total_refresh_hz\":"
         << thinned.config.total_refresh_hz
         << ",\"representative_frame_index\":"
         << thinned.config.representative_frame_index
         << ",\"include_representative_frame\":"
         << (thinned.config.include_representative_frame ? "true" : "false")
         << ",\"include_bucket_sum\":"
         << (thinned.config.include_bucket_sum ? "true" : "false")
         << ",\"include_cumulative\":"
         << (thinned.config.include_cumulative ? "true" : "false")
         << ",\"accumulation_epoch\":" << pipeline_->accumulation_epoch()
         << ",\"threshold\":{\"zlp\":" << thinned.config.threshold.zlp
         << ",\"core_loss\":" << thinned.config.threshold.core_loss << "}"
         << ",\"stats\":{\"products_queued\":"
         << thinned_stats.products_queued
         << ",\"products_published\":"
         << thinned_stats.products_published
         << ",\"products_coalesced\":"
         << thinned_stats.products_coalesced
         << ",\"dropped_no_buffer\":"
         << thinned_stats.products_dropped_no_buffer
         << ",\"send_errors\":" << thinned_stats.send_errors << "}}"
         << ",\"counting\":" << counting_state_json()
         << ",\"processor_state\":" << processor_state_json()
         << ",\"sensor_remap\":" << stem::sensor_remap_description()
         << ",\"effective_config\":"
         << yaml_node_to_json(effective_root_)
         << ",\"pending_config\":" << yaml_node_to_json(pending_root_)
         << "}";
    return json.str();
  }

  mutable std::mutex mu_;
  YAML::Node effective_root_;
  YAML::Node pending_root_;
  stem::ControlServerConfig control_;
  std::shared_ptr<FramePipeline> pipeline_;
  std::atomic<bool>& stop_;
  std::atomic<bool>& restart_requested_;
  bool pending_restart_ = false;
};

// ---------------------------------------------------------------------------
// Frame assembler. Owns the GPU output frame buffer, the placement scratch
// arrays, the pending packet vector, and the live latency samples.
// ---------------------------------------------------------------------------
class FrameAssembler {
 public:
  FrameAssembler(const StemRxConfig& cfg,
                 std::shared_ptr<FramePipeline> pipeline)
      : cfg_(cfg),
        pipeline_(std::move(pipeline)),
        arrival_sequence_(cfg.fpga_tile_headers
                              ? 0xffu : cfg.expected_source_mask & 0xffu),
        expected_source_count_(
            __builtin_popcount(cfg.expected_source_mask & 0xff)),
        rows_per_tensor_(cfg.frames_per_tensor * stem::FRAME_HEIGHT),
        packet_cells_per_frame_(
            cfg.fpga_tile_headers ? stem::FULL_FRAME_TILE_PACKETS
                                 : expected_source_count_ * stem::TILE_PACKETS_PER_SOURCE),
        placement_capacity_(cfg.frames_per_tensor *
                            stem::FULL_FRAME_TILE_PACKETS),
        expected_packets_per_batch_(cfg.frames_per_tensor *
                                    cfg.expected_packets_per_frame()) {
    STEM_CUDA_TRY(cudaMallocHost(reinterpret_cast<void**>(&h_pkt_ptrs_),
                                 sizeof(uint8_t*) * placement_capacity_));
    STEM_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_pkt_ptrs_),
                             sizeof(uint8_t*) * placement_capacity_));
    STEM_CUDA_TRY(
        cudaMallocHost(reinterpret_cast<void**>(&h_placements_),
                       sizeof(stem::PacketPlacement) * placement_capacity_));
    STEM_CUDA_TRY(
        cudaMalloc(reinterpret_cast<void**>(&d_placements_),
                   sizeof(stem::PacketPlacement) * placement_capacity_));
    if (cfg_.sensor_remap) {
      const auto& remap = *cfg_.sensor_remap;
      STEM_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_remap_col_),
                               remap.col.size() * sizeof(uint16_t)));
      STEM_CUDA_TRY(cudaMemcpy(d_remap_col_, remap.col.data(),
                               remap.col.size() * sizeof(uint16_t),
                               cudaMemcpyHostToDevice));
      STEM_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_remap_vflip_),
                               remap.vflip.size()));
      STEM_CUDA_TRY(cudaMemcpy(d_remap_vflip_, remap.vflip.data(),
                               remap.vflip.size(), cudaMemcpyHostToDevice));
      std::cout << "sensor remap '" << remap.name << "' active in the tile gather\n";
    }
    STEM_CUDA_TRY(cudaStreamCreate(&stream_));
    if (cfg_.protect_gather_inputs()) {
      STEM_CUDA_TRY(cudaEventCreateWithFlags(&gather_done_,
                                            cudaEventDisableTiming));
      gather_owners_.reserve(16);
    }

    const uint32_t slot_count =
        cfg.writer.noop ? 1 : std::max<uint32_t>(1, cfg.writer.num_concurrent);
    output_slots_.reserve(slot_count);
    for (uint32_t i = 0; i < slot_count; ++i) {
      auto slot = std::make_unique<OutputSlot>();
      STEM_CUDA_TRY(cudaMalloc(&slot->gpu_u16,
                               static_cast<uint64_t>(cfg.frames_per_tensor) *
                                   stem::FRAME_SIZE_BYTES));
      pipeline_->allocate_slot_buffers(slot.get(), cfg.frames_per_tensor);
      STEM_CUDA_TRY(
          cudaEventCreateWithFlags(&slot->ready, cudaEventDisableTiming));
      output_slots_.push_back(std::move(slot));
    }

    // Reserve once up front so push_back doesn't realloc 19 times.
    if (cfg_.capture_latency) { latencies_us_.reserve(kMaxLatencySamples); }
    const uint32_t total_cells =
        cfg.frames_per_tensor * packet_cells_per_frame_;
    pending_packets_.reserve(placement_capacity_ +
                             cfg.batch_close_slack_packets + 4096);
    current_batch_occupied_.assign(total_cells, 0);
    emit_cell_generation_.assign(total_cells, 0);
    if (cfg.synthetic_source) {
      ensure_header_scratch(cfg.synthetic.packets_per_burst);
      if (cfg.synthetic.validate_output) {
        STEM_CUDA_TRY(cudaMalloc(&validation_mismatches_, sizeof(unsigned long long)));
        STEM_CUDA_TRY(cudaMemset(validation_mismatches_, 0, sizeof(unsigned long long)));
      }
    }
  }

  ~FrameAssembler() {
    if (stream_) { cudaStreamSynchronize(stream_); }
    gather_owners_.clear();
    if (gather_done_) { cudaEventDestroy(gather_done_); }
    bool slots_busy = true;
    while (slots_busy) {
      slots_busy = false;
      for (const auto& slot : output_slots_) {
        if (slot->leased.load(std::memory_order_acquire)) {
          slots_busy = true;
          break;
        }
      }
      if (slots_busy) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
    }
    pending_packets_.clear();
    for (auto& slot : output_slots_) {
      if (slot->gpu_u16) { cudaFree(slot->gpu_u16); }
      if (slot->gpu_float) { cudaFree(slot->gpu_float); }
      if (slot->gpu_reduced) { cudaFree(slot->gpu_reduced); }
      if (slot->gpu_batch_mean) { cudaFree(slot->gpu_batch_mean); }
      if (slot->gpu_blr_baseline) { cudaFree(slot->gpu_blr_baseline); }
      if (slot->ready) { cudaEventDestroy(slot->ready); }
    }
    if (h_pkt_ptrs_) { cudaFreeHost(h_pkt_ptrs_); }
    if (d_pkt_ptrs_) { cudaFree(d_pkt_ptrs_); }
    if (d_remap_col_) { cudaFree(d_remap_col_); }
    if (d_remap_vflip_) { cudaFree(d_remap_vflip_); }
    if (h_placements_) { cudaFreeHost(h_placements_); }
    if (d_placements_) { cudaFree(d_placements_); }
    if (h_burst_ptrs_) { cudaFreeHost(h_burst_ptrs_); }
    if (d_burst_ptrs_) { cudaFree(d_burst_ptrs_); }
    if (h_burst_headers_) { cudaFreeHost(h_burst_headers_); }
    if (d_burst_headers_) { cudaFree(d_burst_headers_); }
    if (validation_mismatches_) { cudaFree(validation_mismatches_); }
    if (stream_) { cudaStreamDestroy(stream_); }
  }

  std::vector<int64_t>& latencies_us() { return latencies_us_; }
  uint64_t tile_packets_ignored() const { return tile_packets_ignored_; }
  uint64_t invalid_headers() const { return invalid_headers_; }
  uint64_t duplicate_packets() const { return duplicate_packets_; }
  uint64_t late_packets() const { return late_packets_; }
  uint64_t incomplete_batches() const { return incomplete_batches_; }
  uint64_t incomplete_missing_total() const {
    return incomplete_missing_total_;
  }
  uint64_t incomplete_missing_max() const { return incomplete_missing_max_; }
  uint64_t output_pool_drops() const { return output_pool_drops_; }
  uint64_t sink_queued() const { return pipeline_ ? pipeline_->queued() : 0; }
  uint64_t sink_written() const { return pipeline_ ? pipeline_->written() : 0; }
  uint64_t sink_errors() const { return pipeline_ ? pipeline_->errors() : 0; }

  void synchronize() { STEM_CUDA_TRY(cudaStreamSynchronize(stream_)); }
  cudaStream_t stream() const { return stream_; }
  uint64_t validation_mismatches() {
    unsigned long long mismatches = 0;
    if (validation_mismatches_) {
      synchronize();
      STEM_CUDA_TRY(cudaMemcpy(&mismatches, validation_mismatches_, sizeof(mismatches),
                               cudaMemcpyDeviceToHost));
    }
    return mismatches;
  }

  // Both device-memory sources enter here with packet-base pointers. Keep
  // parsing, metadata transfers, admission and batch closure identical.
  void process_gpu_packet_batch(uint8_t* const* packets, uint32_t n,
                                const std::shared_ptr<void>& owner,
                                uint64_t* unexpected, uint64_t* frames) {
    ensure_header_scratch(n);
    for (uint32_t i = 0; i < n; ++i) {
      h_burst_ptrs_[i] = packets[i] ? packets[i] + cfg_.header_size : nullptr;
    }
    STEM_CUDA_TRY(cudaMemcpyAsync(d_burst_ptrs_, h_burst_ptrs_, sizeof(uint8_t*) * n,
                                  cudaMemcpyHostToDevice, stream_));
    stem::stem_extract_packet_headers(d_burst_ptrs_, d_burst_headers_, n, stream_,
                                      cfg_.fpga_tile_headers);
    STEM_CUDA_TRY(cudaMemcpyAsync(h_burst_headers_, d_burst_headers_,
                                  sizeof(stem::PacketHeaderInfo) * n,
                                  cudaMemcpyDeviceToHost, stream_));
    synchronize();
    for (uint32_t i = 0; i < n; ++i) {
      if (packets[i]) { admit_packet(packets[i], h_burst_headers_[i], owner, unexpected); }
    }
    try_close_batches(frames);
  }

  // Parse all packets in `burst` and feed them into pending_packets_.
  // The burst's lifetime is now governed by the shared_ptr inside each
  // PacketEntry; once no entries reference it, BurstHolder destructor
  // calls free_all_packets_and_burst_rx().
  void process_burst(daqiri::BurstParams* burst, uint64_t* total_pkts,
                     uint64_t* total_bytes, uint64_t* drops_unexpected_source,
                     uint64_t* frames_assembled) {
    auto holder = std::make_shared<BurstHolder>(burst);
    const auto n = daqiri::get_num_packets(burst);
    *total_pkts += static_cast<uint64_t>(n);
    *total_bytes += daqiri::get_burst_tot_byte(burst);

    validate_packet_layout_once(burst);
    if (cfg_.protect_gather_inputs()) { reclaim_gather_inputs(false); }

    if (cfg_.assemble_by_arrival) {
      if (cfg_.hds && burst->hdr.hdr.num_segs < 2) {
        fail_packet_layout("arrival-order HDS requires two packet segments");
      }
      for (int i = 0; i < n; ++i) {
        const int segment = cfg_.hds ? 1 : 0;
        const auto length = daqiri::get_segment_packet_length(burst, segment, i);
        const uint32_t expected = available_payload_len() +
                                  (cfg_.hds ? 0 : packet_header_segment_len());
        if (static_cast<uint32_t>(length) != expected) {
          fail_packet_layout("arrival-order packet length mismatch at packet " +
                             std::to_string(i) + ": got " +
                             std::to_string(length) + "B expected " +
                             std::to_string(expected) + "B");
        }
        auto* ptr = static_cast<uint8_t*>(
            daqiri::get_segment_packet_ptr(burst, segment, i));
        if (ptr == nullptr) {
          fail_packet_layout("null arrival-order packet pointer");
        }
        admit_arrival_packet(ptr, holder);
        // Close exactly at the bucket boundary, even if a NIC burst spans
        // several buckets. No received header can stall window progression.
        if (current_batch_unique_packets_ >= expected_packets_per_batch_) {
          try_close_batches(frames_assembled);
        }
      }
      return;
    }

    if (cfg_.hds) {
      if (n > 0 && burst->hdr.hdr.num_segs < 2) {
        fail_packet_layout("HDS enabled but burst has " +
                           std::to_string(burst->hdr.hdr.num_segs) +
                           " segment(s); expected at least 2");
      }

      for (int i = 0; i < n; ++i) {
        auto* header_ptr =
            static_cast<uint8_t*>(daqiri::get_segment_packet_ptr(burst, 0, i));
        auto* payload_ptr =
            static_cast<uint8_t*>(daqiri::get_segment_packet_ptr(burst, 1, i));
        if (header_ptr == nullptr || payload_ptr == nullptr) {
          fail_packet_layout(
              "HDS packet " + std::to_string(i) +
              " has null segment pointer(s): seg0=" +
              std::to_string(reinterpret_cast<uintptr_t>(header_ptr)) +
              " seg1=" +
              std::to_string(reinterpret_cast<uintptr_t>(payload_ptr)));
        }

        const stem::PacketHeaderInfo header =
            parse_packet_header(header_ptr + cfg_.header_size);
        admit_packet(payload_ptr, header, holder, drops_unexpected_source);
      }
    } else if (cfg_.gpu_header_extract) {
      burst_packet_ptrs_.resize(static_cast<size_t>(n));
      for (int i = 0; i < n; ++i) {
        auto* ptr =
            static_cast<uint8_t*>(daqiri::get_segment_packet_ptr(burst, 0, i));
        burst_packet_ptrs_[static_cast<size_t>(i)] = ptr;
      }

      process_gpu_packet_batch(burst_packet_ptrs_.data(), static_cast<uint32_t>(n),
                               holder, drops_unexpected_source, frames_assembled);
      return;
    } else {
      for (int i = 0; i < n; ++i) {
        auto* ptr =
            static_cast<uint8_t*>(daqiri::get_segment_packet_ptr(burst, 0, i));
        if (ptr == nullptr) { continue; }

        // host_pinned daqiri buffers are host-readable; read the 64B
        // STEM header directly.
        const stem::PacketHeaderInfo header =
            parse_packet_header(ptr + cfg_.header_size);
        admit_packet(ptr, header, holder, drops_unexpected_source);
      }
    }

    try_close_batches(frames_assembled);
  }

  // Force-emit anything still pending at shutdown. Useful for short
  // smoke runs so we at least get one tensor's worth of work logged.
  void flush(uint64_t* frames_assembled) {
    while (current_batch_unique_packets_ > 0 ||
           (cfg_.fpga_tile_headers && !pending_packets_.empty())) {
      close_batch_and_emit(frames_assembled);
    }
  }

 private:
  static int32_t source_id_to_global_row(uint32_t source_id,
                                         uint32_t row_offset) {
    if (source_id < 4) {
      return 511 - static_cast<int32_t>(row_offset * 4 + source_id);
    }
    if (source_id < 8) {
      return 512 + static_cast<int32_t>(row_offset * 4 + (source_id - 4));
    }
    return -1;
  }

  uint16_t available_payload_len() const {
    return cfg_.effective_payload_size();
  }

  uint16_t packet_header_segment_len() const {
    return static_cast<uint16_t>(cfg_.header_size + cfg_.stem_header_size);
  }

  uint16_t gather_header_len() const {
    return cfg_.hds ? 0 : packet_header_segment_len();
  }

  stem::PacketHeaderInfo parse_packet_header(const uint8_t* stem_hdr) const {
    if (cfg_.fpga_tile_headers) {
      const auto wire = stem::decode_fpga_tile_header(stem_hdr);
      stem::PacketHeaderInfo header{};
      header.row_number = wire.frame_number;
      header.frame_index = wire.frame_number;
      header.source_id = wire.tile_id;
      header.row_offset = wire.tile_slot;
      header.global_row = wire.valid ? 0 : -1;
      return header;
    }
    const uint16_t row_number =
        static_cast<uint16_t>(stem_hdr[stem::STEM_HDR_OFF_ROW_NUMBER_LO]) |
        (static_cast<uint16_t>(stem_hdr[stem::STEM_HDR_OFF_ROW_NUMBER_HI])
         << 8);
    const uint16_t source_id =
        static_cast<uint16_t>(stem_hdr[stem::STEM_HDR_OFF_SOURCE_ID_LO]) |
        (static_cast<uint16_t>(stem_hdr[stem::STEM_HDR_OFF_SOURCE_ID_HI]) << 8);
    const uint32_t row_offset = row_number % stem::ROWS_PER_SOURCE;
    const uint32_t frame_idx = row_number / stem::ROWS_PER_SOURCE;
    const int32_t global_row = source_id_to_global_row(source_id, row_offset);
    uint64_t tx_epoch_us = 0;
    if (cfg_.capture_latency) {
      std::memcpy(&tx_epoch_us, stem_hdr + stem::STEM_HDR_OFF_EPOCH_US,
                  sizeof(tx_epoch_us));
    }

    stem::PacketHeaderInfo header{};
    header.row_number = row_number;
    header.source_id = source_id;
    header.frame_index = static_cast<uint16_t>(frame_idx);
    header.row_offset = static_cast<uint16_t>(row_offset);
    header.global_row = static_cast<int16_t>(global_row);
    header.epoch_us = tx_epoch_us;
    return header;
  }

  [[noreturn]] void fail_packet_layout(const std::string& detail) const {
    throw std::runtime_error("stem_daqiri_rx packet layout error: " + detail);
  }

  void validate_packet_layout_once(daqiri::BurstParams* burst) {
    if (packet_layout_checked_) { return; }
    const auto n = daqiri::get_num_packets(burst);
    if (n <= 0) { return; }

    const uint32_t header_len = packet_header_segment_len();
    const uint32_t payload_len = available_payload_len();

    if (cfg_.hds) {
      if (burst->hdr.hdr.num_segs < 2) {
        fail_packet_layout("HDS enabled but first non-empty burst has " +
                           std::to_string(burst->hdr.hdr.num_segs) +
                           " segment(s); expected at least 2");
      }
      const uint32_t actual_header_len =
          static_cast<uint32_t>(daqiri::get_segment_packet_length(burst, 0, 0));
      const uint32_t actual_payload_len =
          static_cast<uint32_t>(daqiri::get_segment_packet_length(burst, 1, 0));
      if (actual_header_len != header_len ||
          actual_payload_len != payload_len) {
        fail_packet_layout("HDS split mismatch on first packet: seg0=" +
                           std::to_string(actual_header_len) + "B expected " +
                           std::to_string(header_len) +
                           "B, seg1=" + std::to_string(actual_payload_len) +
                           "B expected " + std::to_string(payload_len) + "B");
      }
      std::cout << "stem_daqiri_rx HDS layout verified: seg0="
                << actual_header_len << "B seg1=" << actual_payload_len
                << "B";
      if (cfg_.assemble_by_arrival) {
        std::cout << "; STEM header decoding disabled\n";
      } else if (cfg_.fpga_tile_headers) {
        std::cout << "; FPGA tile header decoding enabled\n";
      } else {
        std::cout << "; epoch_us remains in seg0 at byte "
                  << (cfg_.header_size + stem::STEM_HDR_OFF_EPOCH_US) << "\n";
      }
    } else {
      if (burst->hdr.hdr.num_segs < 1) {
        fail_packet_layout("non-HDS burst has no packet segment");
      }
      const uint32_t actual_packet_len =
          static_cast<uint32_t>(daqiri::get_segment_packet_length(burst, 0, 0));
      const uint32_t expected_packet_len = header_len + payload_len;
      if (actual_packet_len != expected_packet_len) {
        fail_packet_layout(
            "single-segment packet length mismatch on first packet: seg0=" +
            std::to_string(actual_packet_len) + "B expected " +
            std::to_string(expected_packet_len) + "B (header+STEM header " +
            std::to_string(header_len) + "B, payload " +
            std::to_string(payload_len) + "B)");
      }
    }

    packet_layout_checked_ = true;
  }

  // Number of expected sources strictly preceding `source_id` in the mask
  // ordering, used to compact 8 sources of 128 row_offsets each into the
  // 960 tile slots/frame. Matches StemReceiverOp upstream.
  uint32_t expected_source_ordinal(uint16_t source_id) const {
    uint32_t ordinal = 0;
    for (uint32_t s = 0; s < source_id && s < 8; ++s) {
      if ((cfg_.expected_source_mask >> s) & 0x1u) { ordinal++; }
    }
    return ordinal;
  }

  // Translate (source_id, row_offset) into a tile_index. Returns false
  // (and increments tile_packets_ignored_) for packets with
  // row_offset >= TILE_PACKETS_PER_SOURCE: the daqiri test TX still emits
  // 128 rows/source but only 120 of them map to tile slots. The real FPGA
  // source naturally only emits the 120 in-tile packets.
  bool compute_tile_index(const stem::PacketHeaderInfo& header,
                          uint16_t* tile_index) {
    if (header.row_offset >= stem::TILE_PACKETS_PER_SOURCE) {
      tile_packets_ignored_++;
      return false;
    }
    const uint32_t source_ordinal = expected_source_ordinal(header.source_id);
    const uint32_t compact =
        source_ordinal * stem::TILE_PACKETS_PER_SOURCE + header.row_offset;
    if (compact >= packet_cells_per_frame_) {
      tile_packets_ignored_++;
      return false;
    }
    *tile_index = static_cast<uint16_t>(compact);
    return true;
  }

  // Cell index used by the per-batch occupied bitmap and emit-generation
  // dedup map: one cell per (frame, compact tile_index).
  uint64_t packet_cell_index(const PacketEntry& entry,
                             uint64_t relative_frame) const {
    return relative_frame * static_cast<uint64_t>(packet_cells_per_frame_) +
           static_cast<uint64_t>(entry.tile_index);
  }

  // Use the same nearest-cycle unwrap as cpp/stem_receiver_op.h. With
  // row_number wrapping every 16384 rows (= 128 frames per source),
  // frame_idx wraps every 128. We pick the candidate within +-1 cycles
  // of the current ref that is closest to (and prefers <=) the ref.
  uint64_t unwrap_frame_index(uint32_t frame_idx) {
    const int64_t ref = static_cast<int64_t>(frame_unwrap_ref_);
    const int64_t ref_cycle = ref / static_cast<int64_t>(stem::FRAMES_PER_WRAP);
    int64_t best = static_cast<int64_t>(frame_idx) +
                   ref_cycle * static_cast<int64_t>(stem::FRAMES_PER_WRAP);
    int64_t best_dist = std::llabs(best - ref);

    for (int64_t delta = -1; delta <= 1; ++delta) {
      const int64_t cycle = ref_cycle + delta;
      const int64_t candidate =
          static_cast<int64_t>(frame_idx) +
          cycle * static_cast<int64_t>(stem::FRAMES_PER_WRAP);
      const int64_t dist = std::llabs(candidate - ref);
      if (dist < best_dist || (dist == best_dist && candidate <= ref)) {
        best = candidate;
        best_dist = dist;
      }
    }
    if (best < 0) { best = 0; }
    if (best > ref) { frame_unwrap_ref_ = static_cast<uint64_t>(best); }
    return static_cast<uint64_t>(best);
  }

  void ensure_header_scratch(uint32_t n) {
    if (n <= burst_header_capacity_) { return; }
    uint32_t new_capacity =
        burst_header_capacity_ == 0 ? 1024 : burst_header_capacity_;
    while (new_capacity < n) { new_capacity *= 2; }

    if (h_burst_ptrs_) { STEM_CUDA_TRY(cudaFreeHost(h_burst_ptrs_)); }
    if (d_burst_ptrs_) { STEM_CUDA_TRY(cudaFree(d_burst_ptrs_)); }
    if (h_burst_headers_) { STEM_CUDA_TRY(cudaFreeHost(h_burst_headers_)); }
    if (d_burst_headers_) { STEM_CUDA_TRY(cudaFree(d_burst_headers_)); }

    STEM_CUDA_TRY(cudaMallocHost(reinterpret_cast<void**>(&h_burst_ptrs_),
                                 sizeof(uint8_t*) * new_capacity));
    STEM_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_burst_ptrs_),
                             sizeof(uint8_t*) * new_capacity));
    STEM_CUDA_TRY(
        cudaMallocHost(reinterpret_cast<void**>(&h_burst_headers_),
                       sizeof(stem::PacketHeaderInfo) * new_capacity));
    STEM_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&d_burst_headers_),
                             sizeof(stem::PacketHeaderInfo) * new_capacity));
    burst_header_capacity_ = new_capacity;
  }

  void sample_latency_if_needed(const stem::PacketHeaderInfo& header) {
    if (!cfg_.capture_latency || header.source_id != 0 ||
        header.row_offset != 0 || latencies_us_.size() >= kMaxLatencySamples ||
        header.epoch_us == 0) {
      return;
    }
    const uint64_t now_us =
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count();
    if (now_us >= header.epoch_us) {
      latencies_us_.push_back(static_cast<int64_t>(now_us - header.epoch_us));
    }
  }

  void admit_packet(uint8_t* packet_ptr, const stem::PacketHeaderInfo& header,
                    const std::shared_ptr<void>& holder,
                    uint64_t* drops_unexpected_source) {
    if (cfg_.fpga_tile_headers) {
      admit_fpga_packet(packet_ptr, header, holder, drops_unexpected_source);
      return;
    }
    if ((header.source_id >= 8) ||
        !((cfg_.expected_source_mask >> header.source_id) & 0x1u) ||
        header.global_row < 0) {
      (*drops_unexpected_source)++;
      return;
    }

    uint16_t tile_index = 0;
    if (!compute_tile_index(header, &tile_index)) {
      return;  // counted as tile_packets_ignored_
    }

    sample_latency_if_needed(header);

    // Stream-sync: only start admitting packets once we see the
    // canonical (row_number==0, source_id==0) "start of stream" packet.
    // Matches StemReceiverOp::add_pending_packet.
    if (!stream_synced_) {
      if (header.row_number != 0) {
        (*drops_unexpected_source)++;
        return;
      }
      stream_synced_ = true;
      current_batch_start_abs_frame_ = 0;
      frame_unwrap_ref_ = 0;
    }

    const uint64_t abs_frame = unwrap_frame_index(header.frame_index);

    queue_packet(packet_ptr, holder, abs_frame, header.global_row, tile_index,
                 header.row_number, header.source_id);
  }

  void admit_fpga_packet(uint8_t* packet_ptr, const stem::PacketHeaderInfo& header,
                         const std::shared_ptr<void>& holder,
                         uint64_t* drops_unexpected_source) {
    if (header.global_row < 0 || !stem::valid_fpga_tile_id(header.source_id) ||
        header.row_offset >= stem::FPGA_TILES_PER_LINK) {
      invalid_headers_++;
      return;
    }
    if (!cfg_.expected_tile_id_enabled[header.source_id]) {
      (*drops_unexpected_source)++;
      return;
    }
    const int64_t frame = fpga_frame_counter_.unwrap(header.frame_index);
    if (frame < 0 || (stream_synced_ &&
                     static_cast<uint64_t>(frame) < current_batch_start_abs_frame_)) {
      late_packets_++;
      return;
    }
    if (!stream_synced_) {
      stream_synced_ = true;
      // Fixed counter-aligned buckets avoid a permanently partial phase when
      // destinations rotate in blocks (e.g. eight firmware frames per NIC).
      current_batch_start_abs_frame_ = static_cast<uint64_t>(frame) -
          static_cast<uint64_t>(frame) % cfg_.frames_per_tensor;
      std::cout << "stem_daqiri_rx '" << cfg_.interface_name
                << "' synchronized to firmware frame " << frame
                << " (batch starts at " << current_batch_start_abs_frame_ << ")\n";
    }
    const auto tile = stem::fpga_tile_index(
        header.source_id, header.row_offset, cfg_.fpga_zlp_row_first);
    queue_packet(packet_ptr, holder, static_cast<uint64_t>(frame), 0, tile,
                 header.row_number, header.source_id);
  }

  void admit_arrival_packet(uint8_t* packet_ptr,
                            const std::shared_ptr<void>& holder) {
    const auto position = arrival_sequence_.next();
    stream_synced_ = true;
    const auto row_number = static_cast<uint16_t>(
        (position.frame % stem::FRAMES_PER_WRAP) * stem::ROWS_PER_SOURCE +
        position.row_offset);
    queue_packet(packet_ptr, holder, position.frame,
                 static_cast<int16_t>(source_id_to_global_row(
                     position.source, position.row_offset)),
                 position.tile, row_number, position.source);
  }

  void queue_packet(uint8_t* packet_ptr, const std::shared_ptr<void>& holder,
                     uint64_t abs_frame, int16_t global_row, uint16_t tile_index,
                     uint16_t row_number, uint16_t source_id) {
    if (cfg_.fpga_tile_headers &&
        abs_frame < current_batch_start_abs_frame_ + cfg_.frames_per_tensor) {
      const auto cell = (abs_frame - current_batch_start_abs_frame_) *
                            packet_cells_per_frame_ + tile_index;
      if (current_batch_occupied_[cell]) {
        duplicate_packets_++;
        return;
      }
    }
    PacketEntry entry;
    entry.packet_ptr = packet_ptr;
    entry.abs_frame = abs_frame;
    entry.global_row = global_row;
    entry.tile_index = tile_index;
    entry.row_number = row_number;
    entry.source_id = source_id;
    entry.holder = holder;
    pending_packets_.push_back(std::move(entry));

    const uint64_t batch_end =
        current_batch_start_abs_frame_ + cfg_.frames_per_tensor;
    if (abs_frame >= batch_end) {
      future_packet_count_++;
      return;
    }
    if (abs_frame < current_batch_start_abs_frame_) { return; }

    const uint64_t relative_frame = abs_frame - current_batch_start_abs_frame_;
    const uint64_t cell =
        packet_cell_index(pending_packets_.back(), relative_frame);
    // relative_frame < frames_per_tensor and (global_row|tile_index) <
    // cells/frame are both enforced upstream, so cell < total_cells by
    // construction.
    assert(cell < current_batch_occupied_.size());
    if (!current_batch_occupied_[cell]) {
      current_batch_occupied_[cell] = 1;
      current_batch_unique_packets_++;
    }
  }

  void begin_emit_generation() {
    emit_generation_++;
    if (emit_generation_ == 0) {
      std::fill(emit_cell_generation_.begin(), emit_cell_generation_.end(), 0);
      emit_generation_ = 1;
    }
  }

  OutputSlot* acquire_output_slot() {
    for (auto& slot : output_slots_) {
      bool expected = false;
      if (slot->leased.compare_exchange_strong(expected, true,
                                               std::memory_order_acq_rel)) {
        return slot.get();
      }
    }
    output_pool_drops_++;
    return nullptr;
  }

  void release_output_slot(OutputSlot* slot) {
    if (slot != nullptr) {
      slot->leased.store(false, std::memory_order_release);
    }
  }

  // Close batches as long as we have either a complete window's worth of
  // unique packets, OR enough future packets piled up to justify the
  // slack-close.
  void try_close_batches(uint64_t* frames_assembled) {
    while (should_close_current_batch()) {
      close_batch_and_emit(frames_assembled);
    }
  }

  bool should_close_current_batch() const {
    if (!stream_synced_) { return false; }
    if (current_batch_unique_packets_ >= expected_packets_per_batch_) {
      return true;
    }
    if (cfg_.fpga_tile_headers) {
      return future_packet_count_ > 0 &&
             future_packet_count_ >= cfg_.batch_close_slack_packets;
    }
    return current_batch_unique_packets_ > 0 &&
           future_packet_count_ >= cfg_.batch_close_slack_packets;
  }

  void close_batch_and_emit(uint64_t* frames_assembled) {
    if (cfg_.protect_gather_inputs()) { reclaim_gather_inputs(true); }
    const uint64_t batch_end =
        current_batch_start_abs_frame_ + cfg_.frames_per_tensor;

    // Walk pending_packets_ once: copy in-window entries to scratch,
    // keep future entries, drop stale entries.
    uint32_t pkts_to_gather = 0;
    begin_emit_generation();
    auto write_it = pending_packets_.begin();
    for (auto read_it = pending_packets_.begin();
         read_it != pending_packets_.end(); ++read_it) {
      if (read_it->abs_frame < current_batch_start_abs_frame_) {
        // stale: drop, holder refcount goes down when entry is overwritten
        continue;
      }
      if (read_it->abs_frame >= batch_end) {
        // future: retain for next batch
        if (write_it != read_it) { *write_it = std::move(*read_it); }
        ++write_it;
        continue;
      }
      // in-window
      if (pkts_to_gather < placement_capacity_) {
        const uint64_t rel_frame =
            read_it->abs_frame - current_batch_start_abs_frame_;
        const uint64_t cell = packet_cell_index(*read_it, rel_frame);
        // cell < total_cells by construction (see admit_packet).
        assert(cell < emit_cell_generation_.size());
        if (emit_cell_generation_[cell] == emit_generation_) {
          // Duplicate (frame, row|tile) within this close; drop the later copy.
          if (cfg_.fpga_tile_headers) { duplicate_packets_++; }
          continue;
        }
        emit_cell_generation_[cell] = emit_generation_;
        h_pkt_ptrs_[pkts_to_gather] = read_it->packet_ptr;
        stem::PacketPlacement pl;
        pl.global_row = read_it->global_row;
        pl.tile_index = read_it->tile_index;
        pl.relative_frame = static_cast<uint8_t>(rel_frame);
        pl.valid = 1;
        h_placements_[pkts_to_gather] = pl;
        // Retain each consumed burst until the asynchronous gather no longer
        // reads its packets, including closes that share a received burst.
        if (cfg_.protect_gather_inputs() &&
            (gather_owners_.empty() ||
             gather_owners_.back() != read_it->holder)) {
          gather_owners_.push_back(read_it->holder);
        }
        pkts_to_gather++;
      }
      // do NOT write_it++ -- this entry is consumed
    }

    // Only claim a sink slot when we actually have something to gather; this
    // keeps output_pool_drops a true "writer fell behind" signal instead of
    // including empty-window closes.
    OutputSlot* output_slot =
        pkts_to_gather > 0 ? acquire_output_slot() : nullptr;
    if (output_slot != nullptr) {
      STEM_CUDA_TRY(
          cudaMemsetAsync(output_slot->gpu_u16, 0,
                          static_cast<uint64_t>(cfg_.frames_per_tensor) *
                              stem::FRAME_SIZE_BYTES,
                          stream_));
      STEM_CUDA_TRY(cudaMemcpyAsync(d_pkt_ptrs_, h_pkt_ptrs_,
                                    sizeof(uint8_t*) * pkts_to_gather,
                                    cudaMemcpyHostToDevice, stream_));
      STEM_CUDA_TRY(
          cudaMemcpyAsync(d_placements_, h_placements_,
                          sizeof(stem::PacketPlacement) * pkts_to_gather,
                          cudaMemcpyHostToDevice, stream_));

      // The configured wire payload bounds reads. With duplication disabled,
      // missing tile samples retain the zeros from cudaMemsetAsync above.
      // HDS pointers start at seg1 payload byte 0; other pointers start at L2.
      stem::stem_gather_tile_packets_by_placement(
          d_pkt_ptrs_, d_placements_, output_slot->gpu_u16,
          available_payload_len(), gather_header_len(), pkts_to_gather,
          cfg_.frames_per_tensor, stem::FRAME_HEIGHT, stem::FRAME_WIDTH,
          cfg_.tile_duplicate_prefix_to_simulate_payload, stream_,
          cfg_.sample_encoding, cfg_.frame_row_flips(), d_remap_col_,
          d_remap_vflip_);
      if (cfg_.protect_gather_inputs()) {
        STEM_CUDA_TRY(cudaEventRecord(gather_done_, stream_));
        gather_pending_ = true;
      }

      if (validation_mismatches_) {
        stem::validate_synthetic_frames(
            reinterpret_cast<const uint16_t*>(output_slot->gpu_u16),
            current_batch_start_abs_frame_, cfg_.frames_per_tensor,
            cfg_.synthetic.layout, validation_mismatches_, stream_);
      }

      stem::BatchMetadata metadata;
      metadata.receiver_id = cfg_.receiver_id;
      metadata.interface_name = cfg_.interface_name;
      metadata.batch_index = emitted_batches_;
      metadata.first_frame = current_batch_start_abs_frame_;
      metadata.frames = cfg_.frames_per_tensor;
      metadata.received_packets = pkts_to_gather;
      metadata.expected_packets = expected_packets_per_batch_;
      metadata.complete = pkts_to_gather >= expected_packets_per_batch_;
      metadata.arrival_order = cfg_.assemble_by_arrival;
      metadata.fpga_tiles = cfg_.fpga_tile_headers;
      metadata.fpga_zlp_row_first = cfg_.fpga_zlp_row_first;
      metadata.sample_encoding = cfg_.sample_encoding;
      metadata.row_flips = cfg_.frame_row_flips();
      pipeline_->process_slot(output_slot, metadata, stream_);
      output_slot->batch_index = emitted_batches_;
      STEM_CUDA_TRY(cudaEventRecord(output_slot->ready, stream_));
      pipeline_->enqueue(output_slot);
      // frames_assembled counts only batches that produced a GPU tensor;
      // empty closes (pkts_to_gather==0) and pool-starved closes
      // (output_slot==nullptr) do not bump it, so the reported fps reflects
      // real downstream-visible frames.
      (*frames_assembled) += cfg_.frames_per_tensor;
      emitted_batches_++;
    }

    if (cfg_.protect_gather_inputs() && output_slot == nullptr) {
      gather_owners_.clear();
    }

    pending_packets_.erase(write_it, pending_packets_.end());

    if (pkts_to_gather < expected_packets_per_batch_) {
      const uint64_t missing = expected_packets_per_batch_ - pkts_to_gather;
      incomplete_batches_++;
      incomplete_missing_total_ += missing;
      incomplete_missing_max_ = std::max(incomplete_missing_max_, missing);
    }

    current_batch_start_abs_frame_ += cfg_.frames_per_tensor;

    // Recount what is still in the (now-new) current and future windows.
    rebuild_window_counts();
  }

  void rebuild_window_counts() {
    std::fill(current_batch_occupied_.begin(), current_batch_occupied_.end(),
              0);
    current_batch_unique_packets_ = 0;
    future_packet_count_ = 0;
    const uint64_t batch_end =
        current_batch_start_abs_frame_ + cfg_.frames_per_tensor;
    for (const auto& e : pending_packets_) {
      if (e.abs_frame >= batch_end) {
        future_packet_count_++;
      } else if (e.abs_frame >= current_batch_start_abs_frame_) {
        const uint64_t relative_frame =
            e.abs_frame - current_batch_start_abs_frame_;
        const uint64_t cell = packet_cell_index(e, relative_frame);
        // cell < total_cells by construction (see admit_packet).
        assert(cell < current_batch_occupied_.size());
        if (!current_batch_occupied_[cell]) {
          current_batch_occupied_[cell] = 1;
          current_batch_unique_packets_++;
        }
      }
    }
  }

  void reclaim_gather_inputs(bool wait) {
    if (!gather_pending_) { return; }
    if (wait) {
      STEM_CUDA_TRY(cudaEventSynchronize(gather_done_));
    } else {
      const auto status = cudaEventQuery(gather_done_);
      if (status == cudaErrorNotReady) { return; }
      STEM_CUDA_TRY(status);
    }
    gather_owners_.clear();
    gather_pending_ = false;
  }

  const StemRxConfig& cfg_;
  std::shared_ptr<FramePipeline> pipeline_;
  stem::ArrivalOrderSequence arrival_sequence_;
  stem::FpgaFrameCounter fpga_frame_counter_;
  cudaEvent_t gather_done_ = nullptr;
  bool gather_pending_ = false;
  std::vector<std::shared_ptr<void>> gather_owners_;
  const uint32_t expected_source_count_;
  const uint32_t rows_per_tensor_;
  const uint32_t packet_cells_per_frame_;
  const uint32_t placement_capacity_;
  const uint32_t expected_packets_per_batch_;
  uint8_t** h_pkt_ptrs_ = nullptr;
  uint8_t** d_pkt_ptrs_ = nullptr;
  uint16_t* d_remap_col_ = nullptr;   // sensor remap tables (null = none)
  uint8_t* d_remap_vflip_ = nullptr;
  stem::PacketPlacement* h_placements_ = nullptr;
  stem::PacketPlacement* d_placements_ = nullptr;
  cudaStream_t stream_ = nullptr;

  std::vector<PacketEntry> pending_packets_;
  std::vector<uint8_t> current_batch_occupied_;
  std::vector<uint32_t> emit_cell_generation_;
  uint32_t emit_generation_ = 1;
  uint32_t current_batch_unique_packets_ = 0;
  uint32_t future_packet_count_ = 0;
  uint64_t current_batch_start_abs_frame_ = 0;
  uint64_t frame_unwrap_ref_ = 0;
  bool stream_synced_ = false;
  bool packet_layout_checked_ = false;
  uint64_t incomplete_batches_ = 0;
  uint64_t incomplete_missing_total_ = 0;
  uint64_t incomplete_missing_max_ = 0;
  uint64_t invalid_headers_ = 0;
  uint64_t duplicate_packets_ = 0;
  uint64_t late_packets_ = 0;

  std::vector<std::unique_ptr<OutputSlot>> output_slots_;
  uint64_t output_pool_drops_ = 0;
  uint64_t emitted_batches_ = 0;

  // Live latency samples (us).
  std::vector<int64_t> latencies_us_;

  // Packets dropped because their row_offset is >= 120 (outside the 960
  // tiles/frame compact mapping). The daqiri test TX still emits 128
  // rows/source so this is 8 per source per frame in self-test runs; the
  // real FPGA emits only the 120 in-tile packets and this stays at 0.
  uint64_t tile_packets_ignored_ = 0;

  // Device-memory header extraction scratch, grown to the largest seen burst.
  uint32_t burst_header_capacity_ = 0;
  std::vector<uint8_t*> burst_packet_ptrs_;
  uint8_t** h_burst_ptrs_ = nullptr;
  uint8_t** d_burst_ptrs_ = nullptr;
  stem::PacketHeaderInfo* h_burst_headers_ = nullptr;
  stem::PacketHeaderInfo* d_burst_headers_ = nullptr;
  unsigned long long* validation_mismatches_ = nullptr;
};

// ---------------------------------------------------------------------------
// RX worker.
// ---------------------------------------------------------------------------
struct RxRunStats {
  std::atomic<uint64_t> worker_errors{0};
  std::atomic<uint64_t> output_pool_drops{0};
  std::atomic<uint64_t> frames_assembled{0};
};

struct SyntheticResult {
  uint64_t packets = 0;
  uint64_t frames = 0;
  uint64_t mismatches = 0;
  uint64_t incomplete = 0;
  uint64_t pool_drops = 0;
  uint64_t ignored = 0;
  uint64_t unexpected = 0;
  double seconds = 0;
  double max_lag_seconds = 0;
  double final_lag_seconds = 0;
};

// All GPU pools/assemblers must exist before any receiver starts its clock.
// Failure during initialization wakes peers instead of stranding a barrier.
struct SyntheticRun {
  explicit SyntheticRun(size_t receivers) : results(receivers) {}
  std::mutex mutex;
  std::condition_variable cv;
  size_t ready = 0;
  bool started = false;
  std::chrono::steady_clock::time_point start;
  std::vector<SyntheticResult> results;

  std::chrono::steady_clock::time_point arrive(std::atomic<bool>& stop) {
    std::unique_lock<std::mutex> lock(mutex);
    if (++ready == results.size()) {
      start = std::chrono::steady_clock::now();
      started = true;
      cv.notify_all();
    }
    while (!started && !stop.load() && !g_stop_requested) {
      cv.wait_for(lock, std::chrono::milliseconds(50));
    }
    return start;
  }
};

void synthetic_worker(const StemRxConfig& cfg, std::shared_ptr<FramePipeline> pipeline,
                      std::atomic<bool>& stop, RxRunStats& stats, SyntheticRun& run) {
  try {
    const auto& synthetic = cfg.synthetic;
    STEM_CUDA_TRY(cudaSetDevice(static_cast<int>(synthetic.gpu_device)));
    auto pool = std::make_shared<stem::SyntheticPacketPool>(synthetic.layout);
    FrameAssembler assembler(cfg, pipeline);
    std::unique_ptr<stem::SyntheticSpectrum> spectrum;
    if (synthetic.layout.pattern == stem::SyntheticPattern::kSpectrum) {
      spectrum = std::make_unique<stem::SyntheticSpectrum>(cfg.synthetic_spectrum, synthetic.layout);
    }
    {
      std::lock_guard<std::mutex> lock(run.mutex);
      std::cout << "synthetic rx=" << cfg.receiver_id << " ready: packet_pool_bytes="
                << pool->bytes() << " packet_bytes=" << synthetic.layout.packet_bytes()
                << " packets_per_cycle=" << pool->size() << "\n";
      if (spectrum) { std::cout << spectrum->describe() << "\n"; }
    }
    const auto start = run.arrive(stop);
    if (stop.load() || g_stop_requested) { return; }
    auto& result = run.results[cfg.receiver_id];
    const auto elapsed = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };
    const uint64_t packets_per_bucket =
        static_cast<uint64_t>(cfg.frames_per_tensor) * synthetic.layout.packets_per_frame();
    const uint64_t packet_limit = synthetic.buckets_per_receiver * packets_per_bucket;
    double next_report = synthetic.report_interval_seconds;

    while (!stop.load() && !g_stop_requested) {
      double seconds = elapsed();
      if ((cfg.total_time_to_recv_s >= 0 && seconds >= cfg.total_time_to_recv_s) ||
          (packet_limit && result.packets >= packet_limit)) {
        break;
      }
      const uint32_t offset = static_cast<uint32_t>(result.packets % pool->size());
      uint32_t n = std::min(synthetic.packets_per_burst, pool->size() - offset);
      // Never close several buckets in one call using the assembler's shared
      // placement staging buffers. Smaller test buckets need smaller bursts.
      n = static_cast<uint32_t>(std::min<uint64_t>(
          n, packets_per_bucket - result.packets % packets_per_bucket));
      if (packet_limit) { n = static_cast<uint32_t>(std::min<uint64_t>(n, packet_limit - result.packets)); }

      if (!synthetic.maximum_rate) {
        const double due = synthetic.scheduled_seconds(result.packets + n);
        while (!stop.load() && !g_stop_requested && (seconds = elapsed()) < due &&
               (cfg.total_time_to_recv_s < 0 || seconds < cfg.total_time_to_recv_s)) {
          double delay = std::min(0.01, due - seconds);
          if (cfg.total_time_to_recv_s >= 0) {
            delay = std::min(delay, cfg.total_time_to_recv_s - seconds);
          }
          std::this_thread::sleep_for(std::chrono::duration<double>(delay));
        }
        if (stop.load() || g_stop_requested ||
            (cfg.total_time_to_recv_s >= 0 && elapsed() >= cfg.total_time_to_recv_s)) {
          break;
        }
      }

      const uint64_t previous_frames = result.frames;
      // Simulated frames are written into the packets on the assembler's stream, so the
      // header extraction and gather below read them in order.
      if (spectrum) {
        spectrum->fill(pool->packets()[offset], offset, n, result.packets, assembler.stream());
      }
      assembler.process_gpu_packet_batch(pool->packets() + offset, n, pool,
                                          &result.unexpected, &result.frames);
      result.packets += n;
      // Count completed CUDA work rather than just host-side submissions.
      // This also bounds synthetic in-flight work to the production batch size.
      if (result.frames != previous_frames) { assembler.synchronize(); }
      seconds = elapsed();
      const double lag = synthetic.lag_seconds(result.packets, seconds);
      result.max_lag_seconds = std::max(result.max_lag_seconds, lag);
      if (seconds >= next_report) {
        std::lock_guard<std::mutex> lock(run.mutex);
        std::printf("synthetic progress rx=%u elapsed=%.3f packets=%llu completed_frames=%llu "
                    "packet_Gbps=%.3f lag_ms=%.3f\n",
                    cfg.receiver_id, seconds,
                    static_cast<unsigned long long>(result.packets),
                    static_cast<unsigned long long>(result.frames),
                    result.packets * synthetic.layout.packet_bytes() * 8.0 / (seconds * 1e9),
                    lag * 1000.0);
        next_report = seconds + synthetic.report_interval_seconds;
      }
    }

    // Do not flush an incomplete final window into a padded tensor: it would
    // inflate completed throughput and make validation fail on expected zeros.
    assembler.synchronize();
    result.seconds = elapsed();
    result.final_lag_seconds = synthetic.lag_seconds(result.packets, result.seconds);
    result.mismatches = assembler.validation_mismatches();
    result.incomplete = assembler.incomplete_batches();
    result.pool_drops = assembler.output_pool_drops();
    result.ignored = assembler.tile_packets_ignored();
    stats.frames_assembled.fetch_add(result.frames);
    stats.output_pool_drops.fetch_add(result.pool_drops);
    if (result.mismatches || result.incomplete || result.unexpected) {
      stats.worker_errors.fetch_add(1);
    }
    {
      std::lock_guard<std::mutex> lock(run.mutex);
      std::printf("synthetic complete rx=%u elapsed=%.6f packets=%llu frames=%llu "
                  "buckets=%llu trailing_packets=%llu validation_mismatches=%llu "
                  "incomplete=%llu pool_drops=%llu ignored=%llu unexpected=%llu "
                  "max_lag_ms=%.3f final_lag_ms=%.3f\n",
                  cfg.receiver_id, result.seconds,
                  static_cast<unsigned long long>(result.packets),
                  static_cast<unsigned long long>(result.frames),
                  static_cast<unsigned long long>(result.frames / cfg.frames_per_tensor),
                  static_cast<unsigned long long>(result.packets % packets_per_bucket),
                  static_cast<unsigned long long>(result.mismatches),
                  static_cast<unsigned long long>(result.incomplete),
                  static_cast<unsigned long long>(result.pool_drops),
                  static_cast<unsigned long long>(result.ignored),
                  static_cast<unsigned long long>(result.unexpected),
                  result.max_lag_seconds * 1000.0, result.final_lag_seconds * 1000.0);
    }
  } catch (const std::exception& error) {
    {
      std::lock_guard<std::mutex> lock(run.mutex);
      std::cerr << "synthetic receiver " << cfg.receiver_id << " failed: " << error.what() << "\n";
    }
    stats.worker_errors.fetch_add(1);
    stop.store(true);
    run.cv.notify_all();
  } catch (...) {
    stats.worker_errors.fetch_add(1);
    stop.store(true);
    run.cv.notify_all();
    std::cerr << "synthetic receiver failed with unknown exception\n";
  }
}

void print_synthetic_summary(const std::vector<StemRxConfig>& cfgs,
                             const SyntheticRun& run) {
  uint64_t packets = 0, frames = 0, buckets = 0, completed_packet_bytes = 0, input_bytes = 0;
  double seconds = 0, target = 0;
  for (size_t i = 0; i < cfgs.size(); ++i) {
    const auto& result = run.results[i];
    const auto& synthetic = cfgs[i].synthetic;
    seconds = std::max(seconds, result.seconds);
    packets += result.packets;
    frames += result.frames;
    buckets += result.frames / cfgs[i].frames_per_tensor;
    input_bytes += result.packets * synthetic.layout.packet_bytes();
    completed_packet_bytes += result.frames * synthetic.layout.packets_per_frame() *
                              synthetic.layout.packet_bytes();
    if (!synthetic.maximum_rate) { target += synthetic.target_gbps; }
  }
  const double packet_gbps = seconds > 0 ? input_bytes * 8.0 / (seconds * 1e9) : 0;
  const double completed_gbps = seconds > 0 ? completed_packet_bytes * 8.0 / (seconds * 1e9) : 0;
  std::printf("synthetic aggregate receivers=%zu elapsed=%.6f packets=%llu "
              "completed_frames=%llu completed_buckets=%llu packet_Gbps=%.3f "
              "completed_Gbps=%.3f completed_buckets_per_second=%.3f target_Gbps=%.3f\n",
              cfgs.size(), seconds, static_cast<unsigned long long>(packets),
              static_cast<unsigned long long>(frames), static_cast<unsigned long long>(buckets),
              packet_gbps, completed_gbps, seconds > 0 ? buckets / seconds : 0, target);
}

void rx_worker(const StemRxConfig& cfg, std::shared_ptr<FramePipeline> pipeline,
               std::atomic<bool>& stop, RxRunStats& run_stats) {
  try {
    const int port_id = daqiri::get_port_id(cfg.interface_name);
    if (port_id < 0) {
      std::cerr << "Invalid RX interface_name: " << cfg.interface_name << "\n";
      run_stats.worker_errors.fetch_add(1, std::memory_order_relaxed);
      stop.store(true);
      return;
    }

    FrameAssembler asm_state(cfg, std::move(pipeline));

    uint64_t total_pkts = 0;
    uint64_t total_bytes = 0;
    uint64_t drops_unexpected_source = 0;
    uint64_t frames_assembled = 0;
    uint64_t bursts_polled = 0;

    const auto start = std::chrono::steady_clock::now();
    while (!stop.load() && !g_stop_requested) {
      if (cfg.total_time_to_recv_s >= 0.0) {
        const auto elapsed = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
        if (elapsed >= cfg.total_time_to_recv_s) { break; }
      }

      const auto num_rx_queues =
          static_cast<int>(daqiri::get_num_rx_queues(port_id));
      bool got_any = false;
      for (int q = 0; q < num_rx_queues; ++q) {
        daqiri::BurstParams* burst = nullptr;
        if (daqiri::get_rx_burst(&burst, port_id, q) !=
                daqiri::Status::SUCCESS ||
            burst == nullptr) {
          continue;
        }
        got_any = true;
        ++bursts_polled;
        asm_state.process_burst(burst, &total_pkts, &total_bytes,
                                &drops_unexpected_source, &frames_assembled);
      }
      if (!got_any) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
    }

    asm_state.flush(&frames_assembled);

    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    const double gbps =
        secs > 0 ? static_cast<double>(total_bytes) * 8.0 / (secs * 1e9) : 0.0;
    const double fps =
        secs > 0 ? static_cast<double>(frames_assembled) / secs : 0.0;

    std::printf("stem_daqiri_rx complete:\n");
    if (cfg.assemble_by_arrival) {
      std::printf("  assembly mode    : arrival_order (synthetic frame boundaries)\n");
    } else if (cfg.fpga_tile_headers) {
      std::printf("  assembly mode    : fpga_tiles (provisional physical map)\n");
    }
    std::printf("  duration         : %.3f s\n", secs);
    std::printf("  bursts polled    : %lu\n",
                static_cast<unsigned long>(bursts_polled));
    std::printf("  packets received : %lu\n",
                static_cast<unsigned long>(total_pkts));
    std::printf("  bytes received   : %lu\n",
                static_cast<unsigned long>(total_bytes));
    std::printf("  achieved Gbps    : %.3f\n", gbps);
    std::printf("  frames assembled : %lu  (fps %.3f)\n",
                static_cast<unsigned long>(frames_assembled), fps);
    std::printf("  unexpected source: %lu\n",
                static_cast<unsigned long>(drops_unexpected_source));
    std::printf("  tile dropped pkts: %lu%s\n",
                static_cast<unsigned long>(asm_state.tile_packets_ignored()),
                cfg.fpga_tile_headers ? "" : "  (row_offset >= 120)");
    if (cfg.fpga_tile_headers) {
      std::printf("  invalid headers : %lu\n",
                  static_cast<unsigned long>(asm_state.invalid_headers()));
      std::printf("  duplicate packets: %lu\n",
                  static_cast<unsigned long>(asm_state.duplicate_packets()));
    }
    // The previous "out-of-window" counter was a bug -- those packets are
    // now retained across batch boundaries. Report 0 explicitly so any
    // existing parser that grepped that line still works.
    std::printf("  out-of-window    : %lu\n",
                static_cast<unsigned long>(asm_state.late_packets()));
    std::printf("  incomplete batches: %lu\n",
                static_cast<unsigned long>(asm_state.incomplete_batches()));
    std::printf(
        "  incomplete missing: %lu\n",
        static_cast<unsigned long>(asm_state.incomplete_missing_total()));
    std::printf("  incomplete max    : %lu\n",
                static_cast<unsigned long>(asm_state.incomplete_missing_max()));
    std::printf("  sink pool drops  : %lu\n",
                static_cast<unsigned long>(asm_state.output_pool_drops()));
    std::printf("  sink queued      : %lu\n",
                static_cast<unsigned long>(asm_state.sink_queued()));
    std::printf("  sink written     : %lu\n",
                static_cast<unsigned long>(asm_state.sink_written()));
    std::printf("  sink errors      : %lu\n",
                static_cast<unsigned long>(asm_state.sink_errors()));

    if (cfg.capture_latency) {
      auto& lat = asm_state.latencies_us();
      if (lat.empty()) {
        std::printf("  latency samples  : 0 (no epoch_us stamps received)\n");
      } else {
        std::sort(lat.begin(), lat.end());
        const auto pct = [&](double q) {
          const size_t idx = std::min(
              lat.size() - 1, static_cast<size_t>(q * (lat.size() - 1)));
          return lat[idx];
        };
        const int64_t p50 = pct(0.50);
        const int64_t p90 = pct(0.90);
        const int64_t p99 = pct(0.99);
        const int64_t p999 = pct(0.999);
        std::printf("  latency samples  : %lu\n",
                    static_cast<unsigned long>(lat.size()));
        std::printf("  latency p50/p90/p99/p999 us : %ld / %ld / %ld / %ld\n",
                    static_cast<long>(p50), static_cast<long>(p90),
                    static_cast<long>(p99), static_cast<long>(p999));
      }
    }
    run_stats.output_pool_drops.fetch_add(asm_state.output_pool_drops(),
                                          std::memory_order_relaxed);
    run_stats.frames_assembled.fetch_add(frames_assembled,
                                         std::memory_order_relaxed);
  } catch (const std::exception& e) {
    std::cerr << "stem_daqiri_rx worker failed on '" << cfg.interface_name
              << "': " << e.what() << "\n";
    run_stats.worker_errors.fetch_add(1, std::memory_order_relaxed);
    stop.store(true);
  } catch (...) {
    std::cerr << "stem_daqiri_rx worker failed on '" << cfg.interface_name
              << "': unknown exception\n";
    run_stats.worker_errors.fetch_add(1, std::memory_order_relaxed);
    stop.store(true);
  }
}

void print_rx_start(const StemRxConfig& cfg) {
  const uint16_t gather_available_payload_len = cfg.effective_payload_size();

  std::cout << "stem_daqiri_rx starting on '" << cfg.interface_name
            << "' frames_per_tensor=" << cfg.frames_per_tensor
            << " header_size=" << cfg.header_size
            << " stem_header_size=" << cfg.stem_header_size
            << " assembly="
            << (cfg.assemble_by_arrival ? "arrival_order"
                : cfg.fpga_tile_headers ? "fpga_tiles" : "header")
            << " header_format=" << (cfg.fpga_tile_headers ? "fpga_tiles" : "legacy")
            << " packets_per_frame=" << cfg.expected_packets_per_frame()
            << " payload_size=" << gather_available_payload_len
            << " sample_encoding=" << stem::sample_encoding_name(cfg.sample_encoding)
            << " raw_dtype="
            << stem::sample_type_name(stem::decoded_sample_type(cfg.sample_encoding))
            << " flip_top_imaging_rows="
            << (cfg.frame_row_flips().flip_top_imaging_rows ? "true" : "false")
            << " flip_bottom_reference_rows="
            << (cfg.frame_row_flips().flip_bottom_reference_rows ? "true" : "false")
            << " detector_row_layout_version=" << cfg.frame_row_flips().layout_version
            << " gpu_header_extract="
            << (cfg.gpu_header_extract ? "true" : "false")
            << " header_decode="
            << (cfg.assemble_by_arrival ? "disabled" : "enabled")
            << " hds=" << (cfg.hds ? "true" : "false") << " tile_dup_prefix="
            << (cfg.tile_duplicate_prefix_to_simulate_payload ? "true"
                                                              : "false")
            << " gather_available_payload_len=" << gather_available_payload_len
            << " processor.noop=" << (cfg.processor.noop ? "true" : "false")
            << " subtract_dark_frame="
            << (cfg.processor.subtract_dark_frame ? "true" : "false")
            << " apply_valid_pixel_mask="
            << (cfg.processor.apply_valid_pixel_mask ? "true" : "false")
            << " apply_blr_correction="
            << (cfg.processor.apply_blr_correction ? "true" : "false")
            << " apply_dynamic_half_column_mask="
            << (cfg.processor.apply_dynamic_half_column_mask ? "true" : "false")
            << " dynamic_mask_two_sided="
            << (cfg.processor.dynamic_mask_two_sided ? "true" : "false")
            << " writer.noop=" << (cfg.writer.noop ? "true" : "false")
            << " writer.num_concurrent=" << cfg.writer.num_concurrent
            << " source_mask=0x" << std::hex << cfg.expected_source_mask
            << std::dec << " duration=" << cfg.total_time_to_recv_s << " s\n";
  if (cfg.fpga_tile_headers) {
    std::cout << "  expected_tile_ids=[";
    for (size_t i = 0; i < cfg.expected_tile_ids.size(); ++i) {
      if (i != 0) { std::cout << ','; }
      std::cout << cfg.expected_tile_ids[i];
    }
    std::cout << "] fpga_zlp_slot_order="
              << (cfg.fpga_zlp_row_first ? "row_then_read" : "read_then_row")
              << " mapping=provisional payload_order=row_major\n";
  }
}

OutputSlot* acquire_replay_slot(
    const std::vector<std::unique_ptr<OutputSlot>>& slots) {
  for (;;) {
    for (const auto& slot : slots) {
      bool expected = false;
      if (slot->leased.compare_exchange_strong(expected, true,
                                               std::memory_order_acq_rel)) {
        return slot.get();
      }
    }
    std::this_thread::sleep_for(std::chrono::microseconds(100));
  }
}

void wait_for_replay_slots(
    const std::vector<std::unique_ptr<OutputSlot>>& slots) {
  bool busy = true;
  while (busy) {
    busy = false;
    for (const auto& slot : slots) {
      if (slot->leased.load(std::memory_order_acquire)) {
        busy = true;
        break;
      }
    }
    if (busy) { std::this_thread::sleep_for(std::chrono::milliseconds(10)); }
  }
}

int run_hdf5_replay(const YAML::Node& root) {
#ifndef STEM_DAQIRI_HAVE_HDF5
  (void)root;
  std::cerr << "source: hdf5 requested, but stem_daqiri_rx was built "
            << "without HDF5 support\n";
  return 1;
#else
  const ReplayerConfig replayer = parse_replayer_cfg(root);
  const WriterConfig writer = parse_writer_cfg(root);
  const ProcessorConfig processor = parse_processor_cfg(root, YAML::Node{});
  const stem::BurstWriterConfig burst_writer = parse_burst_writer_cfg(root);
  const stem::ThinnedStreamConfig thinned_stream =
      parse_thinned_stream_cfg(root);
  validate_auxiliary_outputs(processor, writer, burst_writer, thinned_stream);
  const stem::CountedOutputConfig counting = parse_counting_cfg(root);
  validate_counting(counting, writer);

  H5::Exception::dontPrint();
  H5::H5File file(replayer.filepath, H5F_ACC_RDONLY);
  H5::DataSet dataset =
      file.openDataSet(normalize_hdf5_dataset_path(replayer.dataset_name));
  H5::DataSpace filespace = dataset.getSpace();
  const int rank = filespace.getSimpleExtentNdims();
  if (rank != 3) {
    throw std::runtime_error("replayer dataset must have shape [frames,H,W]");
  }
  hsize_t dims[3] = {0, 0, 0};
  filespace.getSimpleExtentDims(dims);
  if (replayer.start_frame >= dims[0]) {
    throw std::runtime_error("replayer.start_frame is outside the dataset");
  }
  const H5::DataType dataset_type = dataset.getDataType();
  const bool dataset_integer16 = dataset_type.getClass() == H5T_INTEGER &&
                                 dataset_type.getSize() == sizeof(uint16_t);
  const bool dataset_int16 = dataset_integer16 &&
                             dataset.getIntType().getSign() == H5T_SGN_2;
  const bool dataset_float32 = dataset_type.getClass() == H5T_FLOAT &&
                               dataset_type.getSize() == sizeof(float);
  if (!dataset_integer16 && !dataset_float32) {
    throw std::runtime_error(
        "DAQIRI HDF5 replay expects uint16, int16 or float32 [frames,H,W] input");
  }
  // HDF5 integer data is already decoded. Never apply the wire ADC conversion
  // here, including when an old network stem_rx block is present in the YAML.
  const stem::SampleType input_type = dataset_float32
      ? stem::SampleType::kFloat32
      : dataset_int16 ? stem::SampleType::kInt16 : stem::SampleType::kUint16;
  const H5::DataType memory_type = dataset_float32 ? H5::PredType::NATIVE_FLOAT
      : dataset_int16 ? H5::PredType::NATIVE_INT16 : H5::PredType::NATIVE_UINT16;
  const stem::FrameRowFlips row_flips =
      read_frame_row_flips(dataset).value_or(stem::FrameRowFlips{});
  std::cout << "HDF5 replay input dtype=" << stem::sample_type_name(input_type)
            << " (no wire decoding)\n";

  auto pipeline = std::make_shared<FramePipeline>(
      processor, writer, burst_writer, thinned_stream,
      static_cast<uint32_t>(dims[1]), static_cast<uint32_t>(dims[2]),
      replayer.frames_per_tensor, 1, input_type, row_flips, "none", counting);

  cudaStream_t stream = nullptr;
  STEM_CUDA_TRY(cudaStreamCreate(&stream));
  const uint32_t slot_count =
      writer.noop ? 1 : std::max<uint32_t>(1, writer.num_concurrent);
  std::vector<std::unique_ptr<OutputSlot>> slots;
  slots.reserve(slot_count);
  const uint64_t frame_pixels = dims[1] * dims[2];
  for (uint32_t i = 0; i < slot_count; ++i) {
    auto slot = std::make_unique<OutputSlot>();
    if (dataset_integer16) {
      STEM_CUDA_TRY(cudaMalloc(
          &slot->gpu_u16, static_cast<uint64_t>(replayer.frames_per_tensor) *
                              frame_pixels * sizeof(uint16_t)));
    }
    pipeline->allocate_slot_buffers(slot.get(), replayer.frames_per_tensor);
    STEM_CUDA_TRY(
        cudaEventCreateWithFlags(&slot->ready, cudaEventDisableTiming));
    slots.push_back(std::move(slot));
  }

  const uint64_t available_frames = dims[0] - replayer.start_frame;
  const uint64_t target_frames =
      replayer.count > 0 ? replayer.count : available_frames;
  uint64_t emitted_frames = 0;
  uint64_t current_frame = replayer.start_frame;
  uint64_t emitted_batches = 0;
  std::vector<uint8_t> host_buffer;
  const size_t element_bytes =
      dataset_float32 ? sizeof(float) : sizeof(uint16_t);

  const auto start = std::chrono::steady_clock::now();
  while (emitted_frames < target_frames && !g_stop_requested) {
    if (current_frame >= dims[0]) {
      if (replayer.repeat) {
        current_frame = replayer.start_frame;
      } else {
        break;
      }
    }

    const uint64_t frames_left_in_file = dims[0] - current_frame;
    const uint64_t frames_left_target = target_frames - emitted_frames;
    const uint32_t batch_frames = static_cast<uint32_t>(std::min<uint64_t>(
        {replayer.frames_per_tensor, frames_left_in_file, frames_left_target}));
    if (batch_frames == 0) { break; }

    hsize_t offset[3] = {current_frame, 0, 0};
    hsize_t count[3] = {batch_frames, dims[1], dims[2]};
    filespace.selectHyperslab(H5S_SELECT_SET, count, offset);
    H5::DataSpace memspace(3, count);
    host_buffer.resize(static_cast<size_t>(batch_frames) *
                       static_cast<size_t>(frame_pixels) * element_bytes);
    {
      std::lock_guard<std::mutex> hdf5(stem::hdf5_mutex());
      dataset.read(host_buffer.data(), memory_type, memspace, filespace);
    }

    OutputSlot* slot = acquire_replay_slot(slots);
    STEM_CUDA_TRY(cudaMemcpyAsync(dataset_float32
                                      ? static_cast<void*>(slot->gpu_float)
                                      : static_cast<void*>(slot->gpu_u16),
                                  host_buffer.data(), host_buffer.size(),
                                  cudaMemcpyHostToDevice, stream));
    stem::BatchMetadata metadata;
    metadata.receiver_id = 0;
    metadata.interface_name = "hdf5_replay";
    metadata.batch_index = emitted_batches;
    metadata.first_frame = current_frame;
    metadata.frames = batch_frames;
    metadata.complete = true;
    metadata.row_flips = row_flips;
    pipeline->process_slot(slot, metadata, stream);
    slot->batch_index = emitted_batches++;
    STEM_CUDA_TRY(cudaEventRecord(slot->ready, stream));
    pipeline->enqueue(slot);

    current_frame += batch_frames;
    emitted_frames += batch_frames;
  }

  STEM_CUDA_TRY(cudaStreamSynchronize(stream));
  wait_for_replay_slots(slots);
  pipeline->drain_auxiliary();
  for (auto& slot : slots) {
    if (slot->gpu_u16) { cudaFree(slot->gpu_u16); }
    if (slot->gpu_float) { cudaFree(slot->gpu_float); }
    if (slot->gpu_reduced) { cudaFree(slot->gpu_reduced); }
    if (slot->gpu_batch_mean) { cudaFree(slot->gpu_batch_mean); }
    if (slot->gpu_blr_baseline) { cudaFree(slot->gpu_blr_baseline); }
    if (slot->ready) { cudaEventDestroy(slot->ready); }
  }
  if (stream) { cudaStreamDestroy(stream); }

  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  const double fps =
      secs > 0 ? static_cast<double>(emitted_frames) / secs : 0.0;
  std::printf("stem_daqiri_hdf5_replay complete:\n");
  std::printf("  duration         : %.3f s\n", secs);
  std::printf("  frames replayed  : %lu  (fps %.3f)\n",
              static_cast<unsigned long>(emitted_frames), fps);
  std::printf("  sink queued      : %lu\n",
              static_cast<unsigned long>(pipeline->queued()));
  std::printf("  sink written     : %lu\n",
              static_cast<unsigned long>(pipeline->written()));
  std::printf("  sink errors      : %lu\n",
              static_cast<unsigned long>(pipeline->errors()));
  const auto burst_stats = pipeline->burst_stats();
  std::printf("  burst captures   : %lu written / %lu started\n",
              static_cast<unsigned long>(burst_stats.captures_written),
              static_cast<unsigned long>(burst_stats.captures_started));
  std::printf("  burst buckets    : %lu captured, %lu skipped busy\n",
              static_cast<unsigned long>(burst_stats.buckets_captured),
              static_cast<unsigned long>(burst_stats.buckets_skipped_busy));
  std::printf("  burst rejected   : %lu incomplete, %lu aborted, %lu errors\n",
              static_cast<unsigned long>(
                  burst_stats.buckets_rejected_incomplete),
              static_cast<unsigned long>(burst_stats.aborted_captures),
              static_cast<unsigned long>(burst_stats.errors));
  const auto thinned_stats = pipeline->thinned_stats();
  std::printf("  thinned stream   : %lu published / %lu queued\n",
              static_cast<unsigned long>(thinned_stats.products_published),
              static_cast<unsigned long>(thinned_stats.products_queued));
  std::printf("  thinned drops    : %lu no-buffer, %lu coalesced, %lu send errors\n",
              static_cast<unsigned long>(
                  thinned_stats.products_dropped_no_buffer),
              static_cast<unsigned long>(thinned_stats.products_coalesced),
              static_cast<unsigned long>(thinned_stats.send_errors));
  print_counting_summary(pipeline->counting_state());
  return pipeline->errors() == 0 ? 0 : 1;
#endif
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Usage: " << argv[0] << " <config.yaml> [--seconds N]\n";
    return 1;
  }
  std::signal(SIGINT, on_sigint);

  double cli_seconds = -2.0;
  for (int i = 2; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--seconds" && i + 1 < argc) {
      cli_seconds = std::stod(argv[++i]);
    }
  }

  try {
    const auto root = YAML::LoadFile(argv[1]);
    const std::string source =
        root["source"].as<std::string>(std::string("network"));
    if (source == "hdf5") { return run_hdf5_replay(root); }
    if (source != "network" && source != "synthetic") {
      throw std::runtime_error("source must be 'network', 'hdf5', or 'synthetic'");
    }

    std::vector<StemRxConfig> cfgs = parse_stem_rx_cfgs(root);
    stem::set_sensor_remap_description(cfgs.front().sensor_remap_description_json);
    const stem::BurstWriterConfig burst_writer = parse_burst_writer_cfg(root);
    const stem::ThinnedStreamConfig thinned_stream =
        parse_thinned_stream_cfg(root);
    const stem::ControlServerConfig control = parse_control_cfg(root);
    const stem::LookbackTapConfig lookback = parse_lookback_cfg(root);
    const stem::CountedOutputConfig counting = parse_counting_cfg(root);
    validate_auxiliary_outputs(cfgs.front().processor, cfgs.front().writer,
                               burst_writer, thinned_stream);
    validate_counting(counting, cfgs.front().writer);
    if (lookback.enabled && cfgs.size() != 1) {
      throw std::runtime_error("lookback currently supports exactly one receiver");
    }
    if (burst_writer.enabled || thinned_stream.enabled || counting.enabled) {
      for (const auto& cfg : cfgs) {
        if (cfg.frames_per_tensor != cfgs.front().frames_per_tensor) {
          throw std::runtime_error(
              "burst/thinned/counted outputs require the same frames_per_tensor for "
              "all receivers");
        }
      }
    }
    for (auto& cfg : cfgs) {
      if (cli_seconds > -1.5) { cfg.total_time_to_recv_s = cli_seconds; }
      if (cfg.synthetic_source) {
        cfg.synthetic.duration_seconds = cfg.total_time_to_recv_s;
        cfg.synthetic.validate();
      }
      print_rx_start(cfg);
    }
    if (source == "synthetic") {
      STEM_CUDA_TRY(cudaSetDevice(static_cast<int>(cfgs.front().synthetic.gpu_device)));
      std::cout << "Synthetic packet benchmark: NIC initialization skipped; rates include "
                   "Ethernet/IP/UDP and STEM bytes, exclude FCS/preamble/IFG. "
                   "Payloads repeat every 128 frames. validate_output="
                << (cfgs.front().synthetic.validate_output ? "true" : "false") << "\n";
    }

    if (burst_writer.enabled) {
      std::cout << "burst_writer enabled stage="
                << stem::processing_stage_name(burst_writer.stage)
                << " buckets_per_capture="
                << burst_writer.buckets_per_capture
                << " capture_count=" << burst_writer.capture_count
                << " strict_complete="
                << (burst_writer.strict_complete ? "true" : "false") << "\n";
    }
    if (thinned_stream.enabled) {
      std::cout << "thinned_stream enabled stage="
                << stem::processing_stage_name(thinned_stream.stage)
                << " endpoint=" << thinned_stream.endpoint
                << " total_refresh_hz=" << thinned_stream.total_refresh_hz
                << " representative_frame_index="
                << thinned_stream.representative_frame_index << "\n";
    }
    if (counting.enabled) {
      const auto& t = counting.runtime.thresholds;
      std::cout << "counting enabled method=" << stem::counting_method_name(t.method)
                << " low=" << t.low << " high=" << t.high
                << " select=" << stem::counting_selection_name(t.select)
                << " centroid=" << (counting.runtime.centroid ? "true" : "false")
                << " cluster=" << (counting.runtime.cluster ? "true" : "false")
                << " patch=" << counting.runtime.patch << " format="
                << stem::counted_format_name(counting.runtime.format) << " start_recording="
                << (counting.start_recording ? "true" : "false") << "\n";
    }
    if (control.enabled) {
      std::cout << "control enabled endpoint=" << control.endpoint
                << " runtime_config_path=" << control.runtime_config_path
                << "\n";
    }

    auto pipeline = std::make_shared<FramePipeline>(
        cfgs.front().processor, cfgs.front().writer, burst_writer,
        thinned_stream, stem::FRAME_HEIGHT, stem::FRAME_WIDTH,
        cfgs.front().frames_per_tensor, static_cast<uint32_t>(cfgs.size()),
        stem::decoded_sample_type(cfgs.front().sample_encoding),
        cfgs.front().frame_row_flips(),
        cfgs.front().sensor_remap ? cfgs.front().sensor_remap->name : std::string("none"),
        counting);
    if (pipeline->errors() > 0) { return 1; }
    if (lookback.enabled) {
      pipeline->attach_lookback(std::make_unique<stem::LookbackTap>(
          lookback, stem::FRAME_HEIGHT, stem::FRAME_WIDTH, cfgs.front().frames_per_tensor));
    }

    if (source == "network" && daqiri::daqiri_init(argv[1]) != daqiri::Status::SUCCESS) {
      std::cerr << "daqiri_init failed for " << argv[1] << "\n";
      return 1;
    }

    std::atomic<bool> stop{false};
    std::atomic<bool> restart_requested{false};
    auto runtime_controller = std::make_shared<RuntimeController>(
        root, control, pipeline, stop, restart_requested);
    stem::ControlServer control_server(
        control, [runtime_controller](const std::string& request) {
          return runtime_controller->handle(request);
        });
    RxRunStats run_stats;
    SyntheticRun synthetic_run(cfgs.size());
    std::vector<std::thread> threads;
    threads.reserve(cfgs.size());
    try {
      for (const auto& cfg : cfgs) {
        if (source == "synthetic") {
          threads.emplace_back(synthetic_worker, cfg, pipeline, std::ref(stop),
                               std::ref(run_stats), std::ref(synthetic_run));
        } else {
          threads.emplace_back(rx_worker, cfg, pipeline, std::ref(stop),
                               std::ref(run_stats));
        }
      }
    } catch (...) {
      stop.store(true);
      synthetic_run.cv.notify_all();
      for (auto& thread : threads) { thread.join(); }
      if (source == "network") { daqiri::shutdown(); }
      throw;
    }
    for (auto& t : threads) { t.join(); }
    if (source == "synthetic") { print_synthetic_summary(cfgs, synthetic_run); }

    pipeline->drain_auxiliary();
    const auto burst_stats = pipeline->burst_stats();
    std::printf("stem_daqiri auxiliary output summary:\n");
    std::printf("  burst captures   : %lu written / %lu started\n",
                static_cast<unsigned long>(burst_stats.captures_written),
                static_cast<unsigned long>(burst_stats.captures_started));
    std::printf("  burst buckets    : %lu captured, %lu skipped busy\n",
                static_cast<unsigned long>(burst_stats.buckets_captured),
                static_cast<unsigned long>(
                    burst_stats.buckets_skipped_busy));
    std::printf("  burst rejected   : %lu incomplete, %lu aborted, %lu errors\n",
                static_cast<unsigned long>(
                    burst_stats.buckets_rejected_incomplete),
                static_cast<unsigned long>(burst_stats.aborted_captures),
                static_cast<unsigned long>(burst_stats.errors));
    const auto thinned_stats = pipeline->thinned_stats();
    std::printf("  thinned stream   : %lu published / %lu queued\n",
                static_cast<unsigned long>(thinned_stats.products_published),
                static_cast<unsigned long>(thinned_stats.products_queued));
    std::printf("  thinned drops    : %lu no-buffer, %lu coalesced, %lu send errors\n",
                static_cast<unsigned long>(
                    thinned_stats.products_dropped_no_buffer),
                static_cast<unsigned long>(thinned_stats.products_coalesced),
                static_cast<unsigned long>(thinned_stats.send_errors));
    print_counting_summary(pipeline->counting_state());

    if (source == "network") {
      daqiri::print_stats();
      daqiri::shutdown();
    }
    control_server.stop();
    if (restart_requested.load()) {
      std::cout << "Restart requested from " << control.runtime_config_path
                << "; exiting for the DAQ supervisor\n";
      return kSupervisorRestartExitCode;
    }
    if (run_stats.worker_errors.load(std::memory_order_relaxed) > 0 ||
        run_stats.output_pool_drops.load(std::memory_order_relaxed) > 0 ||
        pipeline->errors() > 0) {
      std::cerr << "stem_daqiri_rx failed: worker_errors="
                << run_stats.worker_errors.load(std::memory_order_relaxed)
                << " output_pool_drops="
                << run_stats.output_pool_drops.load(std::memory_order_relaxed)
                << " sink_errors=" << pipeline->errors() << "\n";
      return 1;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "stem_daqiri_rx failed: " << e.what() << "\n";
    return 1;
  }
}
