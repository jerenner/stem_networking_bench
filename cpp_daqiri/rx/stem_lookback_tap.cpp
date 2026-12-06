/* SPDX-License-Identifier: Apache-2.0 */
#include "stem_lookback_tap.h"

#include <stdexcept>

#ifdef STEM_DAQIRI_HAVE_LOOKBACK

#include <algorithm>
#include <cstdio>
#include <sstream>
#include <vector>

#include "recorder.h"

namespace stem {
namespace {

std::string stats_json(std::vector<double> v) {
  std::ostringstream o;
  if (v.empty()) { return "{\"n\": 0}"; }
  std::sort(v.begin(), v.end());
  const auto pct = [&](double q) {
    return v[std::min(v.size() - 1, static_cast<size_t>(q / 100.0 * static_cast<double>(v.size() - 1) + 0.5))];
  };
  double sum = 0.0;
  for (double x : v) { sum += x; }
  o << "{\"n\": " << v.size() << ", \"mean\": " << sum / static_cast<double>(v.size()) << ", \"p50\": " << pct(50)
    << ", \"p90\": " << pct(90) << ", \"p99\": " << pct(99) << ", \"max\": " << v.back() << "}";
  return o.str();
}

double percentile(std::vector<double> v, double q) {
  if (v.empty()) { return 0.0; }
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(q / 100.0 * static_cast<double>(v.size() - 1) + 0.5))];
}

}  // namespace

struct LookbackTap::Impl {
  LookbackTapConfig config;
  lookback::Plan plan;
  std::unique_ptr<lookback::Recorder> recorder;
  uint32_t frames_per_bucket = 0;
  size_t frame_bytes = 0;
  int64_t seq = 0;
  std::vector<uint64_t> first_frames;
  uint64_t gaps = 0;
  bool finished = false;
};

bool LookbackTap::available() { return true; }

LookbackTap::LookbackTap(const LookbackTapConfig& config, uint32_t height, uint32_t width,
                         uint32_t frames_per_bucket)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = config;
  impl_->plan = lookback::Plan::load(config.plan_dir);
  const auto& plan = impl_->plan;
  if (static_cast<uint32_t>(plan.height) != height || static_cast<uint32_t>(plan.width) != width) {
    throw std::runtime_error("lookback plan frame shape " + std::to_string(plan.height) + "x" +
                             std::to_string(plan.width) + " does not match the receiver's " +
                             std::to_string(height) + "x" + std::to_string(width));
  }
  if (static_cast<uint32_t>(plan.frames_per_bucket) != frames_per_bucket) {
    throw std::runtime_error("lookback plan frames_per_bucket must equal stem_rx.frames_per_tensor (" +
                             std::to_string(frames_per_bucket) + ")");
  }
  impl_->frames_per_bucket = frames_per_bucket;
  impl_->frame_bytes = plan.frame_bytes();
  lookback::RecorderOptions options;
  options.ring_buckets = config.ring_buckets;
  options.result_ring_buckets = config.result_ring_buckets;
  options.staging_buckets = config.staging_buckets;
  options.max_inflight = config.max_inflight;
  options.copy_piece_frames = config.copy_piece_frames;
  options.capture_dir = config.capture_dir;
  options.dump_dir = config.dump_dir;
  options.dump_spectra = config.dump_spectra;
  options.dump_extra = config.dump_extra;
  options.engine = config.engine;
  impl_->recorder = std::make_unique<lookback::Recorder>(impl_->plan, options);
  const double bucket_gb = static_cast<double>(frames_per_bucket) * impl_->frame_bytes / 1e9;
  std::printf("lookback enabled: plan %s, %zu projections, %zu extra features, %zu statistics, trigger engine on "
              "%s; ring %d buckets x %u frames "
              "(%.2f GB on the GPU, look-back %d frames), max_inflight %d, staging %d buckets (%.2f GB pinned), "
              "captures %s\n",
              config.plan_dir.c_str(), plan.projections.size(), plan.features.size(), plan.statistics.size(),
              config.engine.c_str(), config.ring_buckets,
              frames_per_bucket, bucket_gb * config.ring_buckets,
              (config.ring_buckets - config.max_inflight) * static_cast<int>(frames_per_bucket),
              config.max_inflight, config.staging_buckets, bucket_gb * config.staging_buckets,
              config.capture_dir.empty() ? "copied to host only" : config.capture_dir.c_str());
  size_t scan = 0;
  for (const auto& st : plan.statistics) {
    if (st.cls == "scan") {
      scan++;
      continue;
    }
    std::string rules;
    if (st.change > 0) {
      char text[96];
      std::snprintf(text, sizeof text, st.change_abs ? " cusum(change %.4g, %s)" : " cusum(change %.1f %%, %s)",
                    st.change_abs ? st.change : 100.0 * st.change,
                    st.direction > 0 ? "up" : st.direction < 0 ? "down" : "both");
      rules += text;
    } else if (st.cusum) {
      rules += " cusum(fixed k, h)";
    }
    if (st.fast) { rules += " fast"; }
    if (st.has_above) { rules += " above " + std::to_string(st.above); }
    if (st.has_below) { rules += " below " + std::to_string(st.below); }
    if (st.drift > 0) { rules += " drift " + std::to_string(st.drift); }
    std::printf("lookback statistic %s: feature %d / feature %d over %d frames, power %.3g;%s%s\n", st.name.c_str(),
                st.num, st.den, st.m, st.power, rules.c_str(), st.solo ? "" : " (not a trigger on its own)");
  }
  if (scan > 0) { std::printf("lookback scan: %zu bins, each with its own tuned CUSUM\n", scan); }
  for (const auto& c : plan.coincidences) {
    std::printf("lookback coincidence %s: %zu statistics within %lld frames\n", c.name.c_str(), c.stats.size(),
                static_cast<long long>(c.within));
  }
  for (const auto& v : plan.vetoes) {
    std::printf("lookback veto: %s, %lld frames\n", plan.statistics[static_cast<size_t>(v.stat)].name.c_str(),
                static_cast<long long>(v.frames));
  }
  if (plan.periodic_every > 0) {
    std::printf("lookback periodic capture: %lld frames every %lld\n", static_cast<long long>(plan.periodic_frames),
                static_cast<long long>(plan.periodic_every));
  }
  if (plan.false_alarm_frames > 0) {
    std::printf("lookback false-alarm budget: one per %.3g frames, shared by the tuned statistics without their own\n",
                plan.false_alarm_frames);
  }
}

LookbackTap::~LookbackTap() {
  try {
    finish();
  } catch (...) {
  }
}

void LookbackTap::submit(const void* frames, const BatchMetadata& metadata, cudaStream_t stream) {
  auto& s = *impl_;
  if (s.finished) { throw std::runtime_error("lookback submit after finish"); }
  if (!s.first_frames.empty() &&
      metadata.first_frame != s.first_frames.back() + s.frames_per_bucket) {
    s.gaps++;
  }
  s.first_frames.push_back(metadata.first_frame);
  const int nframes = static_cast<int>(std::min(metadata.frames, s.frames_per_bucket));
  uint16_t* dst = s.recorder->acquire(s.seq, stream);
  const cudaError_t copied = cudaMemcpyAsync(dst, frames, static_cast<size_t>(nframes) * s.frame_bytes,
                                             cudaMemcpyDeviceToDevice, stream);
  if (copied != cudaSuccess) {
    throw std::runtime_error(std::string("lookback copy: ") + cudaGetErrorString(copied));
  }
  s.recorder->submit(s.seq, nframes, stream, lookback::now_s());
  s.seq++;
}

void LookbackTap::finish() {
  auto& s = *impl_;
  if (s.finished) { return; }
  s.finished = true;
  auto& rec = *s.recorder;
  rec.finish();

  std::vector<double> gpu_ms, host_ms, latency_ms, handoff_ms, wait_ms, fill_ms, reduce_ms, trigger_ms, engine_host_ms;
  double t0 = 1e300, t1 = 0.0;
  for (const auto& b : rec.buckets()) {
    gpu_ms.push_back(b.gpu_ms);
    fill_ms.push_back(b.fill_ms);
    reduce_ms.push_back(b.reduce_ms);
    trigger_ms.push_back(b.trigger_ms);
    engine_host_ms.push_back(b.engine_host_ms);
    host_ms.push_back((b.t_decided - b.t_seen) * 1e3);
    latency_ms.push_back(b.gpu_ms + (b.t_decided - b.t_seen) * 1e3);
    handoff_ms.push_back((b.t_decided - b.t_due) * 1e3);
    wait_ms.push_back(b.wait_s * 1e3);
    t0 = std::min(t0, b.t_due);
    t1 = std::max(t1, b.t_decided);
  }
  int64_t capture_frames = 0, bytes_copied = 0, bytes_written = 0;
  for (const auto* c : rec.captures()) {
    capture_frames += c->window->end - c->window->start + 1;
    bytes_copied += c->bytes_copied;
    bytes_written += c->bytes_written;
  }
  const int64_t frames = s.seq > 0 ? static_cast<int64_t>(rec.buckets().size()) * s.frames_per_bucket : 0;
  const double elapsed = t1 > t0 ? t1 - t0 : 0.0;
  std::printf("lookback summary: %zu buckets (%lld frames) in %.3f s, first frame %llu, gaps %llu\n",
              rec.buckets().size(), static_cast<long long>(frames), elapsed,
              static_cast<unsigned long long>(s.first_frames.empty() ? 0 : s.first_frames.front()),
              static_cast<unsigned long long>(s.gaps));
  std::printf("lookback latency: bucket handed over -> decided p50 %.3f ms p99 %.3f ms max %.3f ms; "
              "GPU reduce+results p50 %.3f ms; ring copy p50 %.3f ms; producer waits p99 %.3f ms max %.3f ms\n",
              percentile(handoff_ms, 50), percentile(handoff_ms, 99),
              handoff_ms.empty() ? 0.0 : *std::max_element(handoff_ms.begin(), handoff_ms.end()),
              percentile(gpu_ms, 50), percentile(fill_ms, 50), percentile(wait_ms, 99),
              wait_ms.empty() ? 0.0 : *std::max_element(wait_ms.begin(), wait_ms.end()));
  std::printf("lookback captures: %zu triggers, %zu captures (%lld frames, %.2f GB copied, %.2f GB written), "
              "staging waits %lld (%.3f s)\n",
              rec.triggers().size(), rec.captures().size(), static_cast<long long>(capture_frames),
              bytes_copied / 1e9, bytes_written / 1e9, static_cast<long long>(rec.staging_waits()),
              rec.staging_wait_s());
  std::printf("lookback trigger engine (%s): features + engine on the GPU p50 %.3f ms p99 %.3f ms per bucket (reduction "
              "p50 %.3f ms); host side p50 %.3f ms per bucket, of which host engine %.3f ms; %zu fires, %zu tunings, "
              "%lld GPU/host differences, %lld event overflows\n",
              rec.engine_mode().c_str(), percentile(trigger_ms, 50), percentile(trigger_ms, 99),
              percentile(reduce_ms, 50), percentile(host_ms, 50), percentile(engine_host_ms, 50), rec.signals().size(),
              rec.tunings().size(), static_cast<long long>(rec.engine_mismatches()),
              static_cast<long long>(rec.event_overflows()));
  const uint64_t f0 = s.first_frames.empty() ? 0 : s.first_frames.front();
  size_t shown = 0;
  for (const auto& t : rec.triggers()) {
    if (++shown > 200) {
      std::printf("lookback trigger: ... %zu more\n", rec.triggers().size() - 200);
      break;
    }
    std::printf("lookback trigger: frame %lld (receiver frame %llu) %s %s dir %+d onset %lld value %.6g "
                "baseline %.6g z %.2f k %.3f h %.2f\n",
                static_cast<long long>(t.frame), static_cast<unsigned long long>(f0 + t.frame),
                t.coincidence >= 0 ? s.plan.coincidences[static_cast<size_t>(t.coincidence)].name.c_str()
                                   : rec.statistic_name(t.statistic).c_str(),
                lookback::rule_name(t.rule), t.direction, static_cast<long long>(t.onset_estimate), t.value,
                t.baseline, t.z, t.k, t.h);
  }

  if (s.config.report_path.empty()) { return; }
  std::ostringstream o;
  o.precision(10);
  o << "{\n \"plan_dir\": \"" << s.config.plan_dir << "\",\n \"capture_dir\": \"" << s.config.capture_dir
    << "\",\n \"ring_buckets\": " << s.config.ring_buckets << ",\n \"max_inflight\": " << s.config.max_inflight
    << ",\n \"staging_buckets\": " << s.config.staging_buckets << ",\n \"frames_per_bucket\": "
    << s.frames_per_bucket << ",\n \"frame_bytes\": " << s.frame_bytes << ",\n \"device_bytes\": "
    << rec.device_bytes() << ",\n \"pinned_bytes\": " << rec.pinned_bytes() << ",\n \"buckets\": "
    << rec.buckets().size() << ",\n \"frames\": " << frames << ",\n \"first_frame\": " << f0
    << ",\n \"gaps\": " << s.gaps << ",\n \"elapsed_s\": " << elapsed << ",\n \"triggers\": "
    << rec.triggers().size() << ",\n \"captures\": " << rec.captures().size() << ",\n \"capture_frames\": "
    << capture_frames << ",\n \"capture_bytes_copied\": " << bytes_copied << ",\n \"capture_bytes_written\": "
    << bytes_written << ",\n \"staging_waits\": " << rec.staging_waits() << ",\n \"staging_wait_s\": "
    << rec.staging_wait_s() << ",\n \"hot_overflows\": " << rec.hot_overflows()
    << ",\n \"engine\": \"" << rec.engine_mode() << "\",\n \"projections\": " << s.plan.projections.size()
    << ",\n \"extra_features\": " << s.plan.features.size() << ",\n \"statistics\": " << s.plan.statistics.size()
    << ",\n \"fires\": " << rec.signals().size() << ",\n \"engine_mismatches\": " << rec.engine_mismatches()
    << ",\n \"event_overflows\": " << rec.event_overflows() << ",\n \"bucket_reduce_ms\": " << stats_json(reduce_ms)
    << ",\n \"bucket_trigger_ms\": " << stats_json(trigger_ms) << ",\n \"bucket_engine_host_ms\": "
    << stats_json(engine_host_ms)
    << ",\n \"handoff_to_decision_ms\": " << stats_json(handoff_ms) << ",\n \"decision_latency_ms\": "
    << stats_json(latency_ms) << ",\n \"bucket_gpu_ms\": " << stats_json(gpu_ms) << ",\n \"bucket_host_ms\": "
    << stats_json(host_ms) << ",\n \"ring_copy_ms\": " << stats_json(fill_ms) << ",\n \"producer_wait_ms\": "
    << stats_json(wait_ms) << ",\n \"trigger_list\": [";
  for (size_t i = 0; i < rec.triggers().size(); ++i) {
    o << (i ? ",\n  " : "\n  ") << rec.trigger_json(rec.triggers()[i]);
  }
  o << "\n ],\n \"capture_list\": [";
  for (size_t i = 0; i < rec.captures().size(); ++i) {
    o << (i ? ",\n  " : "\n  ") << rec.capture_json(*rec.captures()[i]);
  }
  o << "\n ],\n \"signals\": [";
  for (size_t i = 0; i < rec.signals().size(); ++i) {
    o << (i ? ",\n  " : "\n  ") << rec.signal_json(rec.signals()[i]);
  }
  o << "\n ],\n \"tunings\": [";
  for (size_t i = 0; i < rec.tunings().size(); ++i) {
    o << (i ? ",\n  " : "\n  ") << rec.tuning_json(rec.tunings()[i]);
  }
  o << "\n ]\n}\n";
  if (FILE* f = std::fopen(s.config.report_path.c_str(), "w")) {
    const std::string text = o.str();
    std::fwrite(text.data(), 1, text.size(), f);
    std::fclose(f);
  } else {
    std::fprintf(stderr, "lookback: cannot write %s\n", s.config.report_path.c_str());
  }
  const std::string csv_path = s.config.report_path + ".buckets.csv";
  if (FILE* f = std::fopen(csv_path.c_str(), "w")) {
    std::fprintf(f, "seq,first_frame,t_handoff,t_submit,t_seen,t_decided,ring_copy_ms,gpu_ms,wait_ms,hot,"
                    "reduce_ms,trigger_ms,engine_host_ms,events\n");
    for (const auto& b : rec.buckets()) {
      const uint64_t ff = static_cast<size_t>(b.seq) < s.first_frames.size()
                              ? s.first_frames[static_cast<size_t>(b.seq)] : 0;
      std::fprintf(f, "%lld,%llu,%.6f,%.6f,%.6f,%.6f,%.4f,%.4f,%.4f,%d,%.4f,%.4f,%.4f,%d\n",
                   static_cast<long long>(b.seq), static_cast<unsigned long long>(ff), b.t_due, b.t_submit, b.t_seen,
                   b.t_decided, b.fill_ms, b.gpu_ms, b.wait_s * 1e3, b.hot, b.reduce_ms, b.trigger_ms,
                   b.engine_host_ms, b.events);
    }
    std::fclose(f);
  }
}

}  // namespace stem

#else  // built without the look-back recorder

namespace stem {

struct LookbackTap::Impl {};

bool LookbackTap::available() { return false; }

LookbackTap::LookbackTap(const LookbackTapConfig&, uint32_t, uint32_t, uint32_t) {
  throw std::runtime_error(
      "lookback.enabled=true needs a stem_daqiri_rx built with -DSTEM_DAQIRI_ENABLE_LOOKBACK=ON");
}
LookbackTap::~LookbackTap() = default;
void LookbackTap::submit(const void*, const BatchMetadata&, cudaStream_t) {}
void LookbackTap::finish() {}

}  // namespace stem

#endif
