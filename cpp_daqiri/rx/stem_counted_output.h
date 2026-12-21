/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

#include "stem_aux_output.h"
#include "stem_counting.h"

namespace stem {

// Electron counting of every bucket, saved as a list of hits per frame (opt-in `counting:` block).
// `enabled` allocates the GPU and host buffers at start-up; recording is started and stopped at run
// time. Nothing runs on the GPU while it is not recording. A slow disk never holds up the receiver:
// hits first wait in host memory (host_buffer_mb), and after that whole buckets are left out and
// reported as dropped.
enum class CountedFormat {
  kEvents,  // flat event list, any length, fastest (schema stem.counted.v1)
  kStempy,  // the file stempy's SparseArray writes (version 3); needs scan_shape
};

struct CountingThresholds {
  CountingMethod method = CountingMethod::kLocalMax;
  double low = 0.0;
  double high = 0.0;         // 0 = no upper threshold
  double zlp_low = -1.0;     // < 0: same as low. Columns < processor.blr_zlp_width (EELS frames only)
  double zlp_high = -1.0;    // < 0: same as high
  uint32_t excluded_edge_rows = 0;  // detector reference rows at the top and bottom edge
  CountingSelection select = CountingSelection::kAll;
  double cluster_low = 0.0;         // pixels above this belong to a cluster; 0 = the hit threshold
  uint32_t pristine_max_size = 6;   // pixels
  double pristine_max_length = 0.75;  // rms extent along the longest axis, pixels
};

struct CountedOutputRuntime {
  CountingThresholds thresholds;
  CountedFormat format = CountedFormat::kEvents;
  std::string filepath_template = "/data/stem_counted_{capture}.h5";
  uint64_t max_frames = 0;   // detector frames from the first one recorded; 0 = until stopped
  uint32_t scan_rows = 0;    // scan_shape: [rows, columns], required by kStempy
  uint32_t scan_columns = 0;
  uint32_t frames_per_position = 1;
  // Stored for every hit besides its pixel (kEvents only).
  bool centroid = false;  // 3 x 3 centre of gravity
  bool cluster = false;   // charge and shape of the cluster
  uint32_t patch = 0;     // side of the image patch around the hit: 0 (none), 3, 5 or 7
};

struct CountedOutputConfig {
  bool enabled = false;
  bool start_recording = false;
  // Averaged over a bucket; sizes the GPU buffers together with what the start-up settings store per
  // hit. If more is stored per hit at run time, fewer hits fit.
  uint32_t max_events_per_frame = 65536;
  uint32_t buffers_per_receiver = 4;
  uint32_t host_buffer_mb = 4096;
  std::string capture_counter_file = "/data/.stem_counted_counter";
  CountedOutputRuntime runtime;
};

struct CountedOutputState {
  bool capability_enabled = false;
  bool recording = false;  // accepting buckets
  bool busy = false;       // recording, or still writing what was recorded
  CountedOutputRuntime config;
  std::string current_file;   // file being written, or the last one
  uint64_t frames = 0;        // of the current (or last) recording ...
  uint64_t events = 0;
  uint64_t buckets_dropped = 0;       // no free buffer: disk and host buffer too slow
  uint64_t frames_overflowed = 0;     // more hits than max_events_per_frame allows
  uint64_t incomplete_buckets = 0;    // recorded, but packets were missing
  double last_events_per_frame = 0.0;
  uint32_t bytes_per_event = 0;       // with the current settings
  uint32_t max_events_per_frame = 0;  // with the current settings
  uint64_t host_buffer_bytes = 0;     // hits waiting for the disk
  uint64_t files_written = 0;         // since start-up
  uint64_t errors = 0;
  std::string last_error;
};

CountingMethod parse_counting_method(const std::string& value);
const char* counting_method_name(CountingMethod method);
CountedFormat parse_counted_format(const std::string& value);
const char* counted_format_name(CountedFormat format);
CountingSelection parse_counting_selection(const std::string& value);
const char* counting_selection_name(CountingSelection selection);

class CountedOutput {
 public:
  CountedOutput(const CountedOutputConfig& config, uint32_t height, uint32_t width,
                uint32_t frames_per_bucket, uint32_t receiver_count, uint32_t zlp_width);
  ~CountedOutput();
  CountedOutput(const CountedOutput&) = delete;
  CountedOutput& operator=(const CountedOutput&) = delete;

  bool enabled() const;
  // Counts one bucket on `stream` and queues its hits for the file. Returns without waiting.
  void submit(const void* frames, SampleType type, const BatchMetadata& metadata,
              cudaStream_t stream);

  void configure(const CountedOutputRuntime& runtime);  // only while idle
  void start();
  void stop();   // the file is closed once everything recorded so far is written
  void drain();  // stop and wait for the file to be closed
  CountedOutputState state() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace stem
