/* SPDX-License-Identifier: Apache-2.0 */
#include "stem_synthetic_spectrum.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace stem {
namespace {

void check(cudaError_t result) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string("synthetic spectrum CUDA: ") + cudaGetErrorString(result));
  }
}

constexpr uint32_t kMaxBurstFrames = 40;  // packets_per_burst spans at most 32 frames (+ partial ends)

// Per-frame event parameters for one fill() call.
struct FrameEvents {
  uint64_t first_frame;
  uint32_t frames;
  uint32_t scene[kMaxBurstFrames];
  float lo[kMaxBurstFrames];
  float hi[kMaxBurstFrames];
  float scale[kMaxBurstFrames];
  float mix[kMaxBurstFrames];  // share of the event's scene (the rest is scene 0)
};

struct Model {
  uint32_t width;
  uint32_t zlp_width;
  float gain_core;
  float gain_zlp;
  float read_noise;
  float dose;
  uint32_t adc_max;
  uint64_t seed;
};

__device__ __forceinline__ uint64_t mix64(uint64_t z) {
  z += 0x9e3779b97f4a7c15ull;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

__global__ void fill_spectrum_packets(uint8_t* packets, uint32_t first, uint64_t absolute,
                                      SyntheticLayout layout, FrameEvents events, Model model,
                                      const float* __restrict__ scenes, const float* __restrict__ row_profile,
                                      const float* __restrict__ pedestal, const float* __restrict__ energy) {
  const uint32_t j = blockIdx.x;
  const uint32_t packet = first + j;
  const uint64_t frame = (absolute + j) / layout.packets_per_frame();
  const uint32_t fi = static_cast<uint32_t>(frame - events.first_frame);
  const uint32_t tile = layout.tile(packet);
  const float* expected = scenes + static_cast<uint64_t>(events.scene[fi]) * model.width;
  const float lo = events.lo[fi], hi = events.hi[fi], scale = events.scale[fi], mix = events.mix[fi];
  auto* payload = reinterpret_cast<uint16_t*>(packets + static_cast<uint64_t>(j) * layout.stride_bytes() +
                                              L4_HEADER_SIZE + STEM_HEADER_SIZE);
  const uint64_t frame_key = mix64(model.seed ^ mix64(frame + 0x632be59bd9b4e019ull));
  for (uint32_t i = threadIdx.x; i < TILE_SAMPLES; i += blockDim.x) {
    // Inverse of the native tile map (see validate_synthetic_kernel).
    uint32_t row, col;
    if (tile < 192) {
      row = (tile / 24) * TILE_ZLP_TILE_HEIGHT + i / TILE_ZLP_TILE_WIDTH;
      col = (tile % 24) * TILE_ZLP_TILE_WIDTH + i % TILE_ZLP_TILE_WIDTH;
    } else {
      const uint32_t t = tile - 192;
      row = (t / 24) * TILE_CORE_TILE_HEIGHT + i / TILE_CORE_TILE_WIDTH;
      col = TILE_ZLP_COLUMNS + (t % 24) * TILE_CORE_TILE_WIDTH + i % TILE_CORE_TILE_WIDTH;
    }
    const uint64_t pixel = static_cast<uint64_t>(row) * model.width + col;
    const float e = energy[col];
    const float base = scenes[col];
    float lam = (mix >= 1.0f ? expected[col] : base + mix * (expected[col] - base)) * row_profile[row] * model.dose;
    if (e >= lo && e < hi) { lam *= scale; }
    const uint64_t r1 = mix64(frame_key ^ pixel);
    const uint64_t r2 = mix64(r1 ^ 0xa0761d6478bd642full);
    // Box-Muller pair from r2: z0 for the Poisson normal approximation, z1 for read noise.
    const float u1 = (static_cast<float>(r2 >> 40) + 0.5f) * (1.0f / 16777216.0f);
    const float u2 = static_cast<float>(r2 & 0xffffffu) * (1.0f / 16777216.0f);
    const float rad = sqrtf(-2.0f * __logf(u1));
    float s, c;
    __sincosf(6.2831853f * u2, &s, &c);
    int n = 0;
    if (lam > 0.0f) {
      if (lam < 15.0f) {
        const float u = static_cast<float>(r1 >> 40) * (1.0f / 16777216.0f);
        float p = __expf(-lam), cdf = p;
        while (u > cdf && n < 64) {
          ++n;
          p *= lam / static_cast<float>(n);
          cdf += p;
        }
      } else {
        n = max(0, __float2int_rn(lam + sqrtf(lam) * rad * c));
      }
    }
    const float gain = col < model.zlp_width ? model.gain_zlp : model.gain_core;
    const float adu = pedestal[pixel] + static_cast<float>(n) * gain + model.read_noise * rad * s;
    payload[i] = static_cast<uint16_t>(min(max(__float2int_rn(adu), 0), static_cast<int>(model.adc_max)));
  }
}

std::vector<float> read_floats(const std::string& path, size_t n) {
  std::vector<float> v(n);
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("synthetic spectrum: cannot open " + path); }
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(n * sizeof(float)));
  if (static_cast<size_t>(f.gcount()) != n * sizeof(float)) {
    throw std::runtime_error("synthetic spectrum: short read " + path);
  }
  return v;
}

template <typename T>
T* upload(const std::vector<T>& host) {
  T* device = nullptr;
  check(cudaMalloc(&device, host.size() * sizeof(T)));
  check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return device;
}

}  // namespace

SyntheticSpectrum::SyntheticSpectrum(const SyntheticSpectrumConfig& config, const SyntheticLayout& layout)
    : config_(config), layout_(layout) {
  if (layout.legacy_payload || layout.source_count() != 8) {
    throw std::runtime_error("synthetic spectrum needs native tile payloads from all 8 sources");
  }
  std::ifstream in(config.model_dir + "/model.txt");
  if (!in) { throw std::runtime_error("synthetic spectrum: cannot open " + config.model_dir + "/model.txt"); }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') { continue; }
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    if (key == "height") { ss >> height_; }
    else if (key == "width") { ss >> width_; }
    else if (key == "zlp_width") { ss >> zlp_width_; }
    else if (key == "zlp_lanes") { ss >> lanes_; }
    else if (key == "zlp_lane_width") { ss >> lane_width_; }
    else if (key == "dispersion_eV") { ss >> dispersion_eV_; }
    else if (key == "zlp_column") { ss >> zlp_column_; }
    else if (key == "gain_core_adu") { ss >> gain_core_; }
    else if (key == "gain_zlp_adu") { ss >> gain_zlp_; }
    else if (key == "read_noise_adu") { ss >> read_noise_; }
    else if (key == "adc_max") { ss >> adc_max_; }
    else if (key == "scenes") { ss >> scenes_; }
    else if (key == "scene") {
      uint32_t index = 0;
      std::string name;
      ss >> index >> name;
      if (index != scene_names_.size()) { throw std::runtime_error("synthetic spectrum: scenes out of order"); }
      scene_names_.push_back(name);
    } else {
      throw std::runtime_error("synthetic spectrum: unknown model key " + key);
    }
    if (ss.fail()) { throw std::runtime_error("synthetic spectrum: bad model line: " + line); }
  }
  if (height_ != FRAME_HEIGHT || width_ != FRAME_WIDTH || zlp_width_ != TILE_ZLP_COLUMNS ||
      lanes_ * lane_width_ != zlp_width_ || scenes_ == 0 || scene_names_.size() != scenes_ ||
      !(dispersion_eV_ > 0) || adc_max_ == 0 || adc_max_ > 65535) {
    throw std::runtime_error("synthetic spectrum: model does not match the 1024x3840 tile layout");
  }
  for (const auto& e : config_.events) {
    if (e.scene >= scenes_) { throw std::runtime_error("synthetic spectrum: event scene out of range"); }
  }
  std::vector<float> energy(width_);
  for (uint32_t c = 0; c < width_; ++c) {
    const uint32_t s = c < zlp_width_ ? c % lane_width_ : lane_width_ + (c - zlp_width_);
    energy[c] = static_cast<float>((static_cast<double>(s) - zlp_column_) * dispersion_eV_);
  }
  try {
    d_scenes_ = upload(read_floats(config.model_dir + "/scenes.f32", static_cast<size_t>(scenes_) * width_));
    d_row_ = upload(read_floats(config.model_dir + "/row_profile.f32", height_));
    d_ped_ = upload(read_floats(config.model_dir + "/pedestal.f32", static_cast<size_t>(height_) * width_));
    d_energy_ = upload(energy);
  } catch (...) {
    cudaFree(d_scenes_);
    cudaFree(d_row_);
    cudaFree(d_ped_);
    cudaFree(d_energy_);
    throw;
  }
}

SyntheticSpectrum::~SyntheticSpectrum() {
  cudaFree(d_scenes_);
  cudaFree(d_row_);
  cudaFree(d_ped_);
  cudaFree(d_energy_);
}

void SyntheticSpectrum::fill(uint8_t* packets, uint32_t first, uint32_t n, uint64_t absolute,
                             cudaStream_t stream) {
  if (n == 0) { return; }
  const uint64_t ppf = layout_.packets_per_frame();
  FrameEvents events{};
  events.first_frame = absolute / ppf;
  const uint64_t last = (absolute + n - 1) / ppf;
  if (last - events.first_frame + 1 > kMaxBurstFrames) {
    throw std::runtime_error("synthetic spectrum: burst spans too many frames");
  }
  events.frames = static_cast<uint32_t>(last - events.first_frame + 1);
  for (uint32_t i = 0; i < events.frames; ++i) {
    events.scene[i] = 0;
    events.lo[i] = 1.0f;  // empty window
    events.hi[i] = 0.0f;
    events.scale[i] = 1.0f;
    events.mix[i] = 1.0f;
    for (const auto& e : config_.events) {
      if (!e.active(events.first_frame + i)) { continue; }
      const double grown = e.grown(events.first_frame + i);
      events.scene[i] = e.scene;
      events.mix[i] = static_cast<float>(grown);
      if (e.has_window) {
        events.lo[i] = static_cast<float>(e.lo_eV);
        events.hi[i] = static_cast<float>(e.hi_eV);
        events.scale[i] = static_cast<float>(1.0 + grown * (e.scale - 1.0));
      }
      break;
    }
  }
  Model model{width_, zlp_width_, gain_core_, gain_zlp_, read_noise_,
              static_cast<float>(config_.dose_scale), adc_max_, config_.seed};
  fill_spectrum_packets<<<n, 256, 0, stream>>>(packets, first, absolute, layout_, events, model, d_scenes_,
                                               d_row_, d_ped_, d_energy_);
  check(cudaGetLastError());
}

std::string SyntheticSpectrum::describe() const {
  std::ostringstream o;
  o << "synthetic spectrum: model " << config_.model_dir << " (" << scenes_ << " scenes:";
  for (const auto& name : scene_names_) { o << " " << name; }
  o << "), gain core/zlp " << gain_core_ << "/" << gain_zlp_ << " ADU/e, read noise " << read_noise_
    << " ADU, dose x" << config_.dose_scale << ", seed " << config_.seed << ", " << config_.events.size()
    << " events";
  for (const auto& e : config_.events) {
    o << "\n  event " << (e.label.empty() ? "-" : e.label) << ": frames " << e.start_frame << "+" << e.frames;
    if (e.every_frames) { o << " every " << e.every_frames << (e.count ? " x" + std::to_string(e.count) : " forever"); }
    o << ", scene " << e.scene;
    if (e.has_window) { o << ", [" << e.lo_eV << ", " << e.hi_eV << ") eV x" << e.scale; }
    if (e.ramp_frames) { o << ", ramp over " << e.ramp_frames << " frames"; }
  }
  return o.str();
}

}  // namespace stem
