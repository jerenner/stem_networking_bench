/* SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "stem_synthetic.h"

namespace stem {

// One scheduled change of the synthetic spectrum. Frames [start_frame, start_frame + frames), and
// with every_frames > 0 the same stretch repeated every every_frames frames (count times, or
// without end when count is 0), play scene `scene` of the model with the expected counts in the
// energy window [lo_eV, hi_eV) multiplied by `scale`. With ramp_frames > 0 the change grows linearly
// over that many frames (the scene is mixed in and the scale moves from 1), then holds. The first
// matching event wins.
struct SyntheticSpectrumEvent {
  std::string label;
  uint64_t start_frame = 0;
  uint64_t frames = 0;
  uint64_t every_frames = 0;
  uint64_t count = 1;
  uint32_t scene = 0;
  bool has_window = false;
  double lo_eV = 0.0;
  double hi_eV = 0.0;
  double scale = 1.0;
  uint64_t ramp_frames = 0;

  // How far the change has grown at this (active) frame: 0..1.
  double grown(uint64_t frame) const {
    if (ramp_frames == 0) { return 1.0; }
    const uint64_t d = every_frames == 0 ? frame - start_frame : (frame - start_frame) % every_frames;
    const double g = static_cast<double>(d + 1) / static_cast<double>(ramp_frames);
    return g < 1.0 ? g : 1.0;
  }

  bool active(uint64_t frame) const {
    if (frame < start_frame) { return false; }
    const uint64_t d = frame - start_frame;
    if (every_frames == 0) { return d < frames; }
    if (count != 0 && d / every_frames >= count) { return false; }
    return d % every_frames < frames;
  }
};

struct SyntheticSpectrumConfig {
  // Written by lookback_py/rx_model.py: model.txt, scenes.f32, row_profile.f32, pedestal.f32.
  std::string model_dir;
  uint64_t seed = 1;
  double dose_scale = 1.0;  // multiplies every expected count (beam current)
  std::vector<SyntheticSpectrumEvent> events;
};

// Writes simulated DoEELS raw frames into the payloads of the synthetic tile packets on the GPU,
// on the receiver's stream just before it reads them, so every frame has fresh shot and read
// noise and the spectrum follows the event schedule. Pixel (row, col) of frame f is
//   pedestal(row, col) + gain(col) * Poisson(E(f, col) * row_profile(row) * dose * scale(f, col))
//   + Normal(0, read_noise), rounded and clipped to [0, adc_max],
// with gain_zlp for the ZLP columns and gain_core for the core-loss columns. One electron lands in
// one pixel (no charge sharing) with a fixed deposit, and there are no X-rays.
class SyntheticSpectrum {
 public:
  SyntheticSpectrum(const SyntheticSpectrumConfig& config, const SyntheticLayout& layout);
  ~SyntheticSpectrum();
  SyntheticSpectrum(const SyntheticSpectrum&) = delete;
  SyntheticSpectrum& operator=(const SyntheticSpectrum&) = delete;

  // Rewrites the payloads of n consecutive pool packets: cycle indices first .. first + n - 1,
  // the first at device address `packets` (stride layout.stride_bytes()), whose absolute packet
  // number starts at `absolute`.
  void fill(uint8_t* packets, uint32_t first, uint32_t n, uint64_t absolute, cudaStream_t stream);
  std::string describe() const;

 private:
  SyntheticSpectrumConfig config_;
  SyntheticLayout layout_;
  uint32_t height_ = 0, width_ = 0, zlp_width_ = 0, lanes_ = 0, lane_width_ = 0, scenes_ = 0;
  double dispersion_eV_ = 0.0, zlp_column_ = 0.0;
  float gain_core_ = 0.0f, gain_zlp_ = 0.0f, read_noise_ = 0.0f;
  uint32_t adc_max_ = 4095;
  std::vector<std::string> scene_names_;
  float* d_scenes_ = nullptr;   // [scenes][width] expected electrons per raw column per frame
  float* d_row_ = nullptr;      // [height] beam row profile (sums to 1)
  float* d_ped_ = nullptr;      // [height * width] pedestal (ADU)
  float* d_energy_ = nullptr;   // [width] energy loss of each raw column (eV)
};

}  // namespace stem
