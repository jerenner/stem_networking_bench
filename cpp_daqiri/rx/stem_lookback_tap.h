/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>

#include "stem_aux_output.h"

namespace stem {

// Triggered look-back recorder attached after frame assembly (opt-in `lookback:` block). Every
// assembled uint16 bucket is copied on the GPU into the recorder's ring of buckets and reduced there
// to per-frame spectra and trigger features; the trigger engine runs there too, and a decision thread
// applies the trigger logic and opens capture windows that reach back into the ring. The recorder itself lives in
// ../../lookback/cpp and is compiled in with -DSTEM_DAQIRI_ENABLE_LOOKBACK=ON (default OFF); without it,
// `lookback.enabled: true` is a configuration error. With `enabled: false` (the default) nothing runs.
struct LookbackTapConfig {
  bool enabled = false;
  std::string plan_dir;      // plan.txt, pedestal.f32, row_weight.f32 (lookback_py/plan.py or rx_model.py)
  std::string capture_dir;   // empty: capture frames are copied to pinned host memory but not written
  std::string dump_dir;      // empty: none; else per-frame projections (and spectra with dump_spectra)
  bool dump_spectra = false;
  bool dump_extra = true;    // with dump_dir: also the plan's extra features (scan bins, template scores)
  std::string engine = "gpu";  // trigger engine on the "gpu", on the "host", or "both" (compared per bucket)
  std::string report_path;   // JSON summary written at the end (empty: none)
  int ring_buckets = 64;
  int result_ring_buckets = 512;
  int staging_buckets = 16;
  int max_inflight = 8;
  int copy_piece_frames = 1;
};

class LookbackTap {
 public:
  LookbackTap(const LookbackTapConfig& config, uint32_t height, uint32_t width,
              uint32_t frames_per_bucket);
  ~LookbackTap();
  LookbackTap(const LookbackTap&) = delete;
  LookbackTap& operator=(const LookbackTap&) = delete;

  static bool available();  // built with the recorder

  // Copies one assembled bucket into the recorder ring, ordered after the assembly on `stream`, and
  // queues its reduction. Blocks while the ring slot is still needed (decision or capture copy).
  void submit(const void* frames, const BatchMetadata& metadata, cudaStream_t stream);
  // Drains the recorder, prints a summary and writes the report. Idempotent.
  void finish();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace stem
