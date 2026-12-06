// Look-back recorder bench: replays simulated raw frames into the recorder at
// a paced or unpaced rate, emulating how DAQIRI delivers assembled buckets.
//
//   --source h2d : frames come from pinned host memory (DAQIRI host_pinned path; PCIe H2D per bucket)
//   --source d2d : frames come from a device-resident pool (GPUDirect path: data already in GPU
//                  memory, copied into the ring slot the way process_slot() would)
//
// Example (validation, one pass, every result dumped):
//   lookback_bench --plan RUN/plan --frames-file RUN/frames.u16 --dump OUT/dump --capture-dir OUT/captures
// Example (throughput at 9 GB/s for 65536 frames, captures copied but not written):
//   lookback_bench --plan RUN/plan --frames-file RUN/frames.u16 --source d2d --rate 9 --frames 65536
// Example (sparse events: a quiet pool, and every 32768 frames a 512-frame excursion into another
// stretch of the run, i.e. a step at its start and a step back at its end):
//   lookback_bench ... --pool-start 256 --pool-frames 384 --inject-start 640 --inject-frames 512 --inject-every 32768
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <sys/stat.h>

#include "recorder.h"

using namespace lookback;

#define CUDA_OK(call)                                                                                   \
    do {                                                                                                \
        cudaError_t err_ = (call);                                                                      \
        if (err_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_), __FILE__, __LINE__, \
                    cudaGetErrorString(err_));                                                          \
            exit(2);                                                                                    \
        }                                                                                               \
    } while (0)

struct Args {
    std::string plan, frames_file, source = "h2d", capture_dir, dump_dir, report, label, engine = "gpu";
    double rate_gbps = 0;
    int64_t frames = 0, pool_frames = 0, pool_start = 0;
    int64_t inject_start = 0, inject_frames = 0, inject_every = 0;
    int ring_buckets = 64, result_ring_buckets = 2048, staging_buckets = 32, device = 0, max_inflight = 8, copy_piece_frames = 1;
};

static void usage() {
    fprintf(stderr,
            "usage: lookback_bench --plan DIR --frames-file FILE [--source h2d|d2d] [--rate GB/s]\n"
            "       [--frames N] [--pool-start F] [--pool-frames N] [--ring-buckets N] [--result-ring-buckets N]\n"
            "       [--staging-buckets N] [--max-inflight N] [--capture-dir DIR] [--dump DIR] [--report FILE] [--engine gpu|host|both]\n"
            "       [--label S] [--device N] [--copy-piece-frames N] [--inject-start F --inject-frames M --inject-every N]\n");
    exit(1);
}

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) usage();
            return argv[++i];
        };
        if (k == "--plan") a.plan = val();
        else if (k == "--frames-file") a.frames_file = val();
        else if (k == "--source") a.source = val();
        else if (k == "--rate") a.rate_gbps = atof(val().c_str());
        else if (k == "--frames") a.frames = atoll(val().c_str());
        else if (k == "--pool-frames") a.pool_frames = atoll(val().c_str());
        else if (k == "--pool-start") a.pool_start = atoll(val().c_str());
        else if (k == "--inject-start") a.inject_start = atoll(val().c_str());
        else if (k == "--inject-frames") a.inject_frames = atoll(val().c_str());
        else if (k == "--inject-every") a.inject_every = atoll(val().c_str());
        else if (k == "--ring-buckets") a.ring_buckets = atoi(val().c_str());
        else if (k == "--result-ring-buckets") a.result_ring_buckets = atoi(val().c_str());
        else if (k == "--staging-buckets") a.staging_buckets = atoi(val().c_str());
        else if (k == "--max-inflight") a.max_inflight = atoi(val().c_str());
        else if (k == "--copy-piece-frames") a.copy_piece_frames = atoi(val().c_str());
        else if (k == "--capture-dir") a.capture_dir = val();
        else if (k == "--dump") a.dump_dir = val();
        else if (k == "--engine") a.engine = val();
        else if (k == "--report") a.report = val();
        else if (k == "--label") a.label = val();
        else if (k == "--device") a.device = atoi(val().c_str());
        else usage();
    }
    if (a.plan.empty() || a.frames_file.empty() || (a.source != "h2d" && a.source != "d2d")) usage();
    return a;
}

static double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double idx = p / 100.0 * double(v.size() - 1);
    const size_t lo = size_t(std::floor(idx)), hi = std::min(v.size() - 1, lo + 1);
    return v[lo] + (v[hi] - v[lo]) * (idx - double(lo));
}

static std::string stats_json(const std::vector<double>& v) {
    char b[256];
    double mean = 0;
    for (double x : v) mean += x;
    mean = v.empty() ? 0 : mean / double(v.size());
    snprintf(b, sizeof b, "{\"mean\": %.4f, \"p50\": %.4f, \"p99\": %.4f, \"p999\": %.4f, \"max\": %.4f}", mean,
             pct(v, 50), pct(v, 99), pct(v, 99.9), v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()));
    return b;
}

int main(int argc, char** argv) {
    Args a = parse(argc, argv);
    CUDA_OK(cudaSetDevice(a.device));
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, a.device));
    Plan plan = Plan::load(a.plan);
    const int fpb = plan.frames_per_bucket;
    const size_t frame_bytes = plan.frame_bytes(), pixels = plan.frame_pixels();
    const size_t bucket_bytes = size_t(fpb) * frame_bytes;

    struct stat st {};
    if (stat(a.frames_file.c_str(), &st) != 0) {
        fprintf(stderr, "cannot stat %s\n", a.frames_file.c_str());
        return 1;
    }
    const int64_t all_frames = int64_t(st.st_size / off_t(frame_bytes));
    const int64_t file_frames = all_frames - a.pool_start;
    int64_t pool = a.pool_frames > 0 ? a.pool_frames : (a.source == "d2d" ? 1024 : file_frames);
    pool = std::min(pool, file_frames) / fpb * fpb;
    int64_t total = a.frames > 0 ? a.frames : pool;
    total = total / fpb * fpb;
    if (pool <= 0 || total <= 0) {
        fprintf(stderr, "not enough frames\n");
        return 1;
    }
    const bool inject = a.inject_every > 0;
    if (inject && (a.inject_frames <= 0 || a.inject_frames % fpb != 0 || a.inject_every % fpb != 0 ||
                   a.inject_frames >= a.inject_every || a.inject_start < 0 ||
                   a.inject_start + a.inject_frames > all_frames)) {
        fprintf(stderr, "bad injection: frames and period must be multiples of %d, frames < period, inside the file\n",
                fpb);
        return 1;
    }
    printf("GPU %s (sm_%d%d, %.1f GB, %d copy engines, PCI %02x:%02x), %d x %d frames, %.2f MB/frame, %d frames/bucket\n",
           prop.name, prop.major, prop.minor, double(prop.totalGlobalMem) / 1e9, prop.asyncEngineCount,
           prop.pciBusID, prop.pciDeviceID, plan.height, plan.width, double(frame_bytes) / 1e6, fpb);

    // Load frames [start, start + n) of the file into pinned host memory (h2d) or device memory (d2d).
    const bool host_source = a.source == "h2d";
    auto load_pool = [&](int64_t start, int64_t n) -> uint16_t* {
        uint16_t* out = nullptr;
        FILE* f = fopen(a.frames_file.c_str(), "rb");
        if (!f || fseeko(f, off_t(start) * off_t(frame_bytes), SEEK_SET) != 0) {
            fprintf(stderr, "cannot read %s\n", a.frames_file.c_str());
            exit(1);
        }
        const size_t chunk_frames = 64;
        uint16_t* stage = nullptr;
        if (host_source) CUDA_OK(cudaMallocHost(&out, size_t(n) * frame_bytes));
        else {
            CUDA_OK(cudaMalloc(&out, size_t(n) * frame_bytes));
            CUDA_OK(cudaMallocHost(&stage, chunk_frames * frame_bytes));
        }
        for (int64_t f0 = 0; f0 < n; f0 += int64_t(chunk_frames)) {
            const size_t m = size_t(std::min<int64_t>(int64_t(chunk_frames), n - f0));
            uint16_t* dst = host_source ? out + size_t(f0) * pixels : stage;
            if (fread(dst, frame_bytes, m, f) != m) {
                fprintf(stderr, "short read\n");
                exit(1);
            }
            if (!host_source)
                CUDA_OK(cudaMemcpy(out + size_t(f0) * pixels, stage, m * frame_bytes, cudaMemcpyHostToDevice));
        }
        fclose(f);
        if (stage) cudaFreeHost(stage);
        return out;
    };
    uint16_t* pool_ptr = load_pool(a.pool_start, pool);
    uint16_t* inject_ptr = inject ? load_pool(a.inject_start, a.inject_frames) : nullptr;
    printf("pool: frames %lld..%lld (%.2f GB, %s); streaming %lld frames (%.2f GB) at %s\n",
           (long long)a.pool_start, (long long)(a.pool_start + pool - 1),
           double(pool) * double(frame_bytes) / 1e9, host_source ? "pinned host" : "device", (long long)total,
           double(total) * double(frame_bytes) / 1e9,
           a.rate_gbps > 0 ? (std::to_string(a.rate_gbps) + " GB/s").c_str() : "max rate");
    // Injected excursions: stream positions [k*every + every - frames, (k+1)*every) come from the injection pool.
    std::vector<int64_t> entries;
    if (inject) {
        for (int64_t s = a.inject_every - a.inject_frames; s < total; s += a.inject_every) entries.push_back(s);
        printf("injections: %zu excursions of frames %lld..%lld, one every %lld frames\n", entries.size(),
               (long long)a.inject_start, (long long)(a.inject_start + a.inject_frames - 1), (long long)a.inject_every);
    }

    RecorderOptions ro;
    ro.ring_buckets = a.ring_buckets;
    ro.result_ring_buckets = a.result_ring_buckets;
    ro.staging_buckets = a.staging_buckets;
    ro.max_inflight = a.max_inflight;
    ro.copy_piece_frames = a.copy_piece_frames;
    ro.capture_dir = a.capture_dir;
    ro.dump_dir = a.dump_dir;
    ro.engine = a.engine;
    cudaStream_t copy_stream;
    CUDA_OK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));

    std::vector<double> late_ms, lat_ms, due_ms, gpu_ms, fill_ms, host_ms, wait_ms;
    int64_t late_buckets = 0;
    double t_start = 0, t_fed = 0, t_done = 0, t_last_decided = 0;
    std::string report;
    {
        Recorder rec(plan, ro);
        const double period = a.rate_gbps > 0 ? double(bucket_bytes) / (a.rate_gbps * 1e9) : 0.0;
        const int64_t nb = total / fpb;
        t_start = now_s() + 0.02;
        while (now_s() < t_start) {
        }
        for (int64_t seq = 0; seq < nb; ++seq) {
            const double due = t_start + double(seq + 1) * period;
            if (period > 0) {
                for (;;) {
                    const double dt = due - now_s();
                    if (dt <= 0) break;
                    if (dt > 6e-4) std::this_thread::sleep_for(std::chrono::microseconds(int64_t((dt - 4e-4) * 1e6)));
                }
            }
            const double t_due = period > 0 ? due : now_s();
            uint16_t* dst = rec.acquire(seq, copy_stream);
            const int64_t f0 = seq * fpb;
            const uint16_t* src = pool_ptr + size_t(f0 % pool) * pixels;
            if (inject) {
                const int64_t p = f0 % a.inject_every, q = a.inject_every - a.inject_frames;
                src = p >= q ? inject_ptr + size_t(p - q) * pixels : pool_ptr + size_t(p % pool) * pixels;
            }
            CUDA_OK(cudaMemcpyAsync(dst, src, bucket_bytes,
                                    host_source ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, copy_stream));
            rec.submit(seq, fpb, copy_stream, t_due);
            if (period > 0) {
                const double late = now_s() - due;
                late_ms.push_back(late * 1e3);
                if (late > period) late_buckets++;
            }
        }
        t_fed = now_s();
        rec.finish();
        t_done = now_s();

        for (const BucketRecord& b : rec.buckets()) {
            gpu_ms.push_back(b.gpu_ms);
            fill_ms.push_back(b.fill_ms);
            host_ms.push_back((b.t_decided - b.t_seen) * 1e3);
            lat_ms.push_back(b.gpu_ms + (b.t_decided - b.t_seen) * 1e3);
            due_ms.push_back((b.t_decided - b.t_due) * 1e3);
            wait_ms.push_back(b.wait_s * 1e3);
            t_last_decided = std::max(t_last_decided, b.t_decided);
        }
        int64_t cap_frames = 0, cap_bytes = 0, cap_written = 0;
        double first_open = 1e300, last_written = 0, write_span = 0;
        for (const CaptureRecord* c : rec.captures()) {
            cap_frames += c->window->end - c->window->start + 1;
            cap_bytes += c->bytes_copied;
            cap_written += c->bytes_written;
            first_open = std::min(first_open, c->t_opened);
            last_written = std::max(last_written, c->t_written);
        }
        if (cap_written > 0) write_span = last_written - first_open;
        const double elapsed = t_last_decided - t_start;
        const double gbps = double(total) * double(frame_bytes) / elapsed / 1e9;
        char head[2048];
        snprintf(head, sizeof head,
                 "{\n \"label\": \"%s\",\n \"gpu\": \"%s\",\n \"sm\": \"%d%d\",\n \"copy_engines\": %d,\n"
                 " \"source\": \"%s\",\n \"rate_target_GBps\": %.3f,\n \"frames\": %lld,\n \"frame_bytes\": %zu,\n"
                 " \"frames_per_bucket\": %d,\n \"pool_start\": %lld,\n \"pool_frames\": %lld,\n \"ring_buckets\": %d,\n"
                 " \"max_inflight\": %d,\n"
                 " \"ring_frames\": %d,\n \"ring_GB\": %.3f,\n \"result_ring_frames\": %d,\n \"device_bytes\": %zu,\n"
                 " \"pinned_bytes\": %zu,\n \"elapsed_s\": %.4f,\n \"feed_s\": %.4f,\n \"finish_s\": %.4f,\n"
                 " \"achieved_GBps\": %.3f,\n \"achieved_fps\": %.1f,\n \"late_buckets\": %lld,\n"
                 " \"triggers\": %zu,\n \"captures\": %zu,\n \"capture_frames\": %lld,\n \"capture_bytes_copied\": %lld,\n"
                 " \"capture_bytes_written\": %lld,\n \"capture_write_span_s\": %.3f,\n \"staging_waits\": %lld,\n"
                 " \"staging_wait_s\": %.4f,\n \"hot_overflows\": %lld,\n",
                 a.label.c_str(), prop.name, prop.major, prop.minor, prop.asyncEngineCount, a.source.c_str(),
                 a.rate_gbps, (long long)total, frame_bytes, fpb, (long long)a.pool_start, (long long)pool,
                 a.ring_buckets, a.max_inflight,
                 a.ring_buckets * fpb,
                 double(a.ring_buckets) * double(bucket_bytes) / 1e9, a.result_ring_buckets * fpb, rec.device_bytes(),
                 rec.pinned_bytes(), elapsed, t_fed - t_start, t_done - t_fed, gbps,
                 double(total) / elapsed, (long long)late_buckets, rec.triggers().size(), rec.captures().size(),
                 (long long)cap_frames, (long long)cap_bytes, (long long)cap_written, write_span,
                 (long long)rec.staging_waits(), rec.staging_wait_s(), (long long)rec.hot_overflows());
        report = head;
        report += " \"capture_duty\": " + std::to_string(double(cap_frames) / double(total)) + ",\n";
        report += " \"copy_piece_frames\": " + std::to_string(a.copy_piece_frames) + ",\n";
        report += " \"device\": " + std::to_string(a.device) + ",\n";
        if (inject) {
            // Each excursion has two steps: entry (quiet -> injected stretch) and exit (back to quiet).
            // A trigger is attributed to the latest step at or before it, if within attribute_frames;
            // anything else (including triggers in the quiet stretches) counts as unattributed.
            const int64_t attribute_frames = 1024;
            struct Step {
                int64_t frame;
                bool entry;
                int64_t first;
            };
            std::vector<Step> steps;
            for (int64_t e : entries) {
                steps.push_back({e, true, -1});
                if (e + a.inject_frames < total) steps.push_back({e + a.inject_frames, false, -1});
            }
            int64_t unattributed = 0;
            for (const Trigger& t : rec.triggers()) {
                Step* best = nullptr;
                for (Step& s : steps) {
                    if (s.frame > t.frame) break;
                    best = &s;
                }
                if (!best || t.frame - best->frame > attribute_frames) {
                    unattributed++;
                    continue;
                }
                if (best->first < 0) best->first = t.frame;
            }
            std::vector<double> entry_delay, exit_delay;
            int64_t n_exit = 0, entries_captured = 0;
            for (const Step& s : steps) {
                if (!s.entry) n_exit++;
                if (s.first >= 0) (s.entry ? entry_delay : exit_delay).push_back(double(s.first - s.frame));
            }
            for (int64_t e : entries)
                for (const CaptureRecord* c : rec.captures())
                    if (c->window->start <= e && e <= c->window->end) {
                        entries_captured++;
                        break;
                    }
            char b[1024];
            snprintf(b, sizeof b,
                     " \"inject_start\": %lld,\n \"inject_frames\": %lld,\n \"inject_every\": %lld,\n"
                     " \"injections\": %zu,\n \"entries_detected\": %zu,\n \"exits\": %lld,\n"
                     " \"exits_detected\": %zu,\n \"entries_captured\": %lld,\n \"unattributed_triggers\": %lld,\n",
                     (long long)a.inject_start, (long long)a.inject_frames, (long long)a.inject_every, entries.size(),
                     entry_delay.size(), (long long)n_exit, exit_delay.size(), (long long)entries_captured,
                     (long long)unattributed);
            report += b;
            report += " \"entry_delay_frames\": " + stats_json(entry_delay) + ",\n";
            report += " \"exit_delay_frames\": " + stats_json(exit_delay) + ",\n";
            printf("injections: entries detected %zu/%zu (first trigger p50 %.0f, max %.0f frames after the step), "
                   "exits detected %zu/%lld, entries inside a capture %lld/%zu, unattributed triggers %lld\n",
                   entry_delay.size(), entries.size(), pct(entry_delay, 50),
                   entry_delay.empty() ? 0.0 : *std::max_element(entry_delay.begin(), entry_delay.end()),
                   exit_delay.size(), (long long)n_exit, (long long)entries_captured, entries.size(),
                   (long long)unattributed);
        }
        report += " \"bucket_fill_ms\": " + stats_json(fill_ms) + ",\n";
        report += " \"bucket_gpu_ms\": " + stats_json(gpu_ms) + ",\n";
        report += " \"bucket_host_ms\": " + stats_json(host_ms) + ",\n";
        report += " \"decision_latency_ms\": " + stats_json(lat_ms) + ",\n";
        report += " \"due_to_decision_ms\": " + stats_json(due_ms) + ",\n";
        report += " \"producer_wait_ms\": " + stats_json(wait_ms) + ",\n";
        report += " \"producer_late_ms\": " + stats_json(late_ms) + "\n}\n";

        printf("%lld frames in %.3f s: %.2f GB/s, %.0f frames/s (target %s); late buckets %lld\n", (long long)total,
               elapsed, gbps, double(total) / elapsed,
               a.rate_gbps > 0 ? (std::to_string(a.rate_gbps) + " GB/s").c_str() : "max", (long long)late_buckets);
        printf("GPU per bucket (queue+kernels+results) p50 %.3f ms p99 %.3f ms max %.3f ms; "
               "fill p50 %.3f ms\n", pct(gpu_ms, 50), pct(gpu_ms, 99), gpu_ms.empty() ? 0 : *std::max_element(gpu_ms.begin(), gpu_ms.end()),
               pct(fill_ms, 50));
        printf("decision latency (fill done -> CUSUM done) p50 %.3f ms p99 %.3f ms max %.3f ms\n", pct(lat_ms, 50),
               pct(lat_ms, 99), lat_ms.empty() ? 0 : *std::max_element(lat_ms.begin(), lat_ms.end()));
        printf("%zu triggers, %zu captures (%lld frames, %.2f GB copied, %.2f GB written), staging waits %lld (%.3f s)\n",
               rec.triggers().size(), rec.captures().size(), (long long)cap_frames, double(cap_bytes) / 1e9,
               double(cap_written) / 1e9, (long long)rec.staging_waits(), rec.staging_wait_s());
    }
    if (!a.report.empty()) {
        if (FILE* f = fopen(a.report.c_str(), "w")) {
            fwrite(report.data(), 1, report.size(), f);
            fclose(f);
        }
    }
    for (uint16_t* p : {pool_ptr, inject_ptr}) {
        if (!p) continue;
        if (host_source) cudaFreeHost(p);
        else cudaFree(p);
    }
    cudaStreamDestroy(copy_stream);
    return 0;
}
