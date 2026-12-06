// Triggered look-back recorder. See recorder.h.
#include "recorder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <sstream>
#include <stdexcept>

#include <sys/stat.h>
#include <unistd.h>

#define CUDA_OK(call)                                                                                   \
    do {                                                                                                \
        cudaError_t err_ = (call);                                                                      \
        if (err_ != cudaSuccess) {                                                                      \
            fprintf(stderr, "CUDA error %s at %s:%d: %s\n", cudaGetErrorName(err_), __FILE__, __LINE__, \
                    cudaGetErrorString(err_));                                                          \
            throw std::runtime_error("CUDA error");                                                     \
        }                                                                                               \
    } while (0)

namespace lookback {

double now_s() {
    using clk = std::chrono::steady_clock;
    static const clk::time_point t0 = clk::now();
    return std::chrono::duration<double>(clk::now() - t0).count();
}

static void make_dir(const std::string& d) {
    if (!d.empty()) mkdir(d.c_str(), 0755);
}

static std::string num(double v) {
    char b[40];
    snprintf(b, sizeof b, "%.17g", v);
    return b;
}

Recorder::Recorder(const Plan& plan, const RecorderOptions& opt)
    : plan_(plan),
      opt_(opt),
      g_(make_params(plan)),
      fpb_(plan.frames_per_bucket),
      K_(int(plan.projections.size())),
      S_(plan.columns),
      E_(int(plan.features.size())),
      engine_(plan),
      tlogic_(plan),
      logic_(plan) {
    if (opt_.engine != "gpu" && opt_.engine != "host" && opt_.engine != "both")
        throw std::runtime_error("engine must be gpu, host or both");
    use_gpu_ = opt_.engine != "host";
    use_host_ = opt_.engine != "gpu";
    if (opt_.ring_buckets < 4) throw std::runtime_error("ring too small");
    if (opt_.max_inflight < 1 || opt_.max_inflight >= opt_.ring_buckets) throw std::runtime_error("bad max_inflight");
    if (opt_.result_ring_buckets < opt_.ring_buckets + 16) throw std::runtime_error("result ring too small");
    consts_.upload(plan);
    scratch_.allocate(plan, fpb_, opt_.hot_capacity);
    trig_.allocate(plan, fpb_);
    const size_t bucket_bytes = size_t(fpb_) * plan.frame_bytes();
    CUDA_OK(cudaMalloc(&d_ring_, bucket_bytes * size_t(opt_.ring_buckets)));
    CUDA_OK(cudaMalloc(&d_spectra_, sizeof(float) * size_t(fpb_) * S_));
    CUDA_OK(cudaMalloc(&d_proj_, sizeof(double) * size_t(fpb_) * K_));
    CUDA_OK(cudaMalloc(&d_delta_, sizeof(double) * size_t(fpb_)));
    device_bytes_ = bucket_bytes * size_t(opt_.ring_buckets) + plan.pedestal.size() * 4 +
                    size_t(fpb_) * (size_t(plan.width) * 4 + size_t(S_) * 4 + size_t(K_) * 8 + 8) +
                    size_t(opt_.hot_capacity) * 4 + trig_.bytes;
    const size_t RB = size_t(opt_.result_ring_buckets);
    CUDA_OK(cudaMallocHost(&h_spectra_, sizeof(float) * RB * fpb_ * S_));
    CUDA_OK(cudaMallocHost(&h_proj_, sizeof(double) * RB * fpb_ * K_));
    CUDA_OK(cudaMallocHost(&h_delta_, sizeof(double) * RB * fpb_));
    CUDA_OK(cudaMallocHost(&h_hot_, sizeof(int) * RB * (1 + fpb_)));
    if (E_ > 0) CUDA_OK(cudaMallocHost(&h_extra_, sizeof(double) * RB * fpb_ * E_));
    CUDA_OK(cudaMallocHost(&h_events_, sizeof(Event) * RB * size_t(trig_.capacity)));
    CUDA_OK(cudaMallocHost(&h_event_count_, sizeof(int) * RB));
    pinned_bytes_ = RB * fpb_ * (sizeof(float) * S_ + sizeof(double) * (K_ + E_) + sizeof(double) + sizeof(int)) +
                    RB * (sizeof(Event) * size_t(trig_.capacity) + sizeof(int)) +
                    size_t(opt_.staging_buckets) * bucket_bytes;
    for (int i = 0; i < opt_.staging_buckets; ++i) {
        uint16_t* p = nullptr;
        CUDA_OK(cudaMallocHost(&p, bucket_bytes));
        staging_.push_back(p);
        free_chunks_.push_back(i);
    }
    CUDA_OK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
    CUDA_OK(cudaStreamCreateWithFlags(&capture_stream_, cudaStreamNonBlocking));
    slots_.resize(size_t(opt_.ring_buckets));
    for (auto& s : slots_) {
        CUDA_OK(cudaEventCreate(&s.ev_issue));
        CUDA_OK(cudaEventCreate(&s.ev_fill));
        CUDA_OK(cudaEventCreate(&s.ev_reduced));
        CUDA_OK(cudaEventCreate(&s.ev_trigger));
        CUDA_OK(cudaEventCreate(&s.ev_done));
    }
    if (!opt_.dump_dir.empty()) {
        make_dir(opt_.dump_dir);
        const char* names[5] = {"spectra.f32", "proj.f64", "delta.f64", "hot.u32", "extra.f64"};
        for (int i = opt_.dump_spectra ? 0 : 1; i < 5; ++i) {
            if (i == 4 && (E_ == 0 || !opt_.dump_extra)) continue;
            dump_[i] = fopen((opt_.dump_dir + "/" + names[i]).c_str(), "wb");
            if (!dump_[i]) throw std::runtime_error("cannot open dump file");
        }
    }
    make_dir(opt_.capture_dir);
    decision_thread_ = std::thread(&Recorder::decision_loop, this);
    copy_thread_ = std::thread(&Recorder::copy_loop, this);
    write_thread_ = std::thread(&Recorder::write_loop, this);
}

Recorder::~Recorder() {
    finish();
    for (auto& s : slots_) {
        cudaEventDestroy(s.ev_issue);
        cudaEventDestroy(s.ev_fill);
        cudaEventDestroy(s.ev_reduced);
        cudaEventDestroy(s.ev_trigger);
        cudaEventDestroy(s.ev_done);
    }
    for (auto* p : staging_) cudaFreeHost(p);
    cudaFreeHost(h_spectra_);
    cudaFreeHost(h_proj_);
    cudaFreeHost(h_delta_);
    cudaFreeHost(h_hot_);
    if (h_extra_) cudaFreeHost(h_extra_);
    cudaFreeHost(h_events_);
    cudaFreeHost(h_event_count_);
    cudaFree(d_ring_);
    cudaFree(d_spectra_);
    cudaFree(d_proj_);
    cudaFree(d_delta_);
    cudaStreamDestroy(compute_stream_);
    cudaStreamDestroy(capture_stream_);
    scratch_.release();
    trig_.release();
    consts_.release();
    for (auto* c : caps_) delete c;
}

// ---------------------------------------------------------------------------
// Producer side

uint16_t* Recorder::acquire(int64_t seq, cudaStream_t stream) {
    Slot& s = slot(seq);
    const double t0 = now_s();
    std::unique_lock<std::mutex> lk(mu_);
    if (seq != latest_acquired_ + 1) throw std::runtime_error("acquire() must be called in bucket order");
    cv_.wait(lk, [&] {
        return (s.seq < 0 || (s.decided && s.holds == 0)) && seq - decided_ < opt_.max_inflight;
    });
    s.wait_s = now_s() - t0;
    s.seq = seq;
    s.decided = false;
    s.submitted = false;
    s.nframes = 0;
    latest_acquired_ = seq;
    lk.unlock();
    CUDA_OK(cudaEventRecord(s.ev_issue, stream));
    return slot_ptr(seq);
}

void Recorder::submit(int64_t seq, int nframes, cudaStream_t stream, double t_due) {
    Slot& s = slot(seq);
    CUDA_OK(cudaEventRecord(s.ev_fill, stream));
    CUDA_OK(cudaStreamWaitEvent(compute_stream_, s.ev_fill, 0));
    reduce_bucket(g_, consts_, scratch_, slot_ptr(seq), nframes, d_spectra_, d_proj_, d_delta_, compute_stream_);
    CUDA_OK(cudaEventRecord(s.ev_reduced, compute_stream_));
    extra_features(trig_, d_spectra_, d_delta_, nframes, compute_stream_);
    if (use_gpu_) engine_step(trig_, d_proj_, nframes, seq * fpb_, compute_stream_);
    CUDA_OK(cudaEventRecord(s.ev_trigger, compute_stream_));
    const size_t rb = size_t(seq % opt_.result_ring_buckets);
    if (E_ > 0)
        CUDA_OK(cudaMemcpyAsync(h_extra_ + rb * fpb_ * E_, trig_.extra, sizeof(double) * size_t(nframes) * E_,
                                cudaMemcpyDeviceToHost, compute_stream_));
    if (use_gpu_) {
        CUDA_OK(cudaMemcpyAsync(h_event_count_ + rb, trig_.event_count, sizeof(int), cudaMemcpyDeviceToHost,
                                compute_stream_));
        CUDA_OK(cudaMemcpyAsync(h_events_ + rb * size_t(trig_.capacity), trig_.events,
                                sizeof(Event) * size_t(trig_.capacity), cudaMemcpyDeviceToHost, compute_stream_));
    }
    CUDA_OK(cudaMemcpyAsync(h_spectra_ + rb * fpb_ * S_, d_spectra_, sizeof(float) * size_t(nframes) * S_,
                            cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_OK(cudaMemcpyAsync(h_proj_ + rb * fpb_ * K_, d_proj_, sizeof(double) * size_t(nframes) * K_,
                            cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_OK(cudaMemcpyAsync(h_delta_ + rb * fpb_, d_delta_, sizeof(double) * size_t(nframes), cudaMemcpyDeviceToHost,
                            compute_stream_));
    CUDA_OK(cudaMemcpyAsync(h_hot_ + rb * (1 + fpb_), scratch_.hot_counts, sizeof(int) * size_t(1 + nframes),
                            cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_OK(cudaEventRecord(s.ev_done, compute_stream_));
    {
        std::lock_guard<std::mutex> lk(mu_);
        s.nframes = nframes;
        s.t_due = t_due;
        s.t_submit = now_s();
        s.submitted = true;
        submitted_ = seq + 1;
    }
    cv_.notify_all();
}

// ---------------------------------------------------------------------------
// Decision thread: CUSUM per frame, capture windows, slot holds.

void Recorder::hold_for_new_capture(CaptureRecord* rec, int64_t seq) {
    rec->first_bucket = rec->window->start / fpb_;
    for (int64_t b = rec->first_bucket; b <= seq; ++b) {
        Slot& s = slot(b);
        if (s.seq != b) throw std::runtime_error("capture start no longer in the ring");
        s.holds++;
    }
    rec->held_hi = seq;
}

// Counts the differences between the GPU engine's events of a bucket and the host engine's.
static int64_t compare_events(const std::vector<Event>& a, const std::vector<Event>& b) {
    auto close = [](double x, double y) {
        return x == y || std::fabs(x - y) <= 1e-9 * std::max({std::fabs(x), std::fabs(y), 1e-300});
    };
    int64_t bad = a.size() > b.size() ? int64_t(a.size() - b.size()) : int64_t(b.size() - a.size());
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        const Event &x = a[i], &y = b[i];
        const bool same = x.frame == y.frame && x.stat == y.stat && x.kind == y.kind && x.rule == y.rule &&
                          x.direction == y.direction && x.onset == y.onset && close(x.z, y.z) && close(x.g, y.g) &&
                          close(x.baseline, y.baseline) && close(x.sigma, y.sigma) && close(x.value, y.value) &&
                          close(x.k, y.k) && close(x.h, y.h) && close(x.k2, y.k2) && close(x.h2, y.h2) &&
                          close(x.ref, y.ref);
        if (!same) bad++;
    }
    return bad;
}

void Recorder::decision_loop() {
    std::vector<Trigger> fired;
    std::vector<Event> events, host_events;
    int64_t last_frame = -1;
    for (int64_t seq = 0;; ++seq) {
        Slot* sp = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] {
                Slot& s = slot(seq);
                return (s.seq == seq && s.submitted) || (finishing_ && seq >= submitted_);
            });
            Slot& s = slot(seq);
            if (!(s.seq == seq && s.submitted)) break;
            sp = &s;
        }
        Slot& s = *sp;
        cudaError_t q;
        while ((q = cudaEventQuery(s.ev_done)) == cudaErrorNotReady) std::this_thread::yield();
        CUDA_OK(q);
        BucketRecord br;
        br.seq = seq;
        br.t_seen = now_s();
        br.t_due = s.t_due;
        br.t_submit = s.t_submit;
        br.wait_s = s.wait_s;
        CUDA_OK(cudaEventElapsedTime(&br.fill_ms, s.ev_issue, s.ev_fill));
        CUDA_OK(cudaEventElapsedTime(&br.gpu_ms, s.ev_fill, s.ev_done));
        CUDA_OK(cudaEventElapsedTime(&br.reduce_ms, s.ev_fill, s.ev_reduced));
        CUDA_OK(cudaEventElapsedTime(&br.trigger_ms, s.ev_reduced, s.ev_trigger));
        const size_t rb = size_t(seq % opt_.result_ring_buckets);
        const float* spec = h_spectra_ + rb * fpb_ * S_;
        const double* proj = h_proj_ + rb * fpb_ * K_;
        const double* extra = E_ > 0 ? h_extra_ + rb * fpb_ * E_ : nullptr;
        const double* delta = h_delta_ + rb * fpb_;
        const int* hot = h_hot_ + rb * (1 + fpb_);
        const int nf = s.nframes;
        br.hot = hot[0];
        if (hot[0] > opt_.hot_capacity) hot_overflows_++;
        if (dump_[0]) fwrite(spec, sizeof(float), size_t(nf) * S_, dump_[0]);
        if (dump_[1]) {
            fwrite(proj, sizeof(double), size_t(nf) * K_, dump_[1]);
            fwrite(delta, sizeof(double), size_t(nf), dump_[2]);
            fwrite(hot + 1, sizeof(int), size_t(nf), dump_[3]);
        }
        if (dump_[4]) fwrite(extra, sizeof(double), size_t(nf) * E_, dump_[4]);

        // The bucket's events, in frame order: from the GPU engine, the host engine, or both (compared).
        events.clear();
        if (use_gpu_) {
            int n = h_event_count_[rb];
            if (n > trig_.capacity) {
                event_overflows_++;
                n = trig_.capacity;
            }
            const Event* src = h_events_ + rb * size_t(trig_.capacity);
            events.assign(src, src + n);
            sort_events(events);
        }
        if (use_host_) {
            const double th = now_s();
            host_events.clear();
            for (int i = 0; i < nf; ++i)
                engine_.process(seq * fpb_ + i, proj + size_t(i) * K_, extra ? extra + size_t(i) * E_ : nullptr,
                                host_events);
            br.engine_host_ms = float((now_s() - th) * 1e3);
            if (use_gpu_) engine_mismatches_ += compare_events(events, host_events);
            else events.swap(host_events);
        }
        br.events = int(events.size());
        size_t ei = 0;
        for (int i = 0; i < nf; ++i) {
            const int64_t frame = seq * fpb_ + i;
            fired.clear();
            tlogic_.on_frame(frame, fired);
            for (; ei < events.size() && events[ei].frame <= frame; ++ei) {
                const Event& e = events[ei];
                if (e.kind == EV_TUNE) {
                    tunings_.push_back(tuning_from_event(e));
                    continue;
                }
                Signal sg;
                sg.e = e;
                sg.disposition = tlogic_.on_fire(e, fired);
                signals_.push_back(sg);
            }
            std::lock_guard<std::mutex> lk(mu_);
            for (Trigger& t : fired) {
                const int64_t oldest = std::max<int64_t>(0, latest_acquired_ - opt_.ring_buckets + 1) * fpb_;
                bool created = false;
                CaptureWindow* w = logic_.on_trigger(t, oldest, &created, &t.held);
                t.capture = w ? w->id : int(caps_.size()) - 1;
                triggers_.push_back(t);
                if (created) {
                    auto* rec = new CaptureRecord();
                    rec->window = w;
                    rec->t_opened = now_s();
                    hold_for_new_capture(rec, seq);
                    caps_.push_back(rec);
                }
            }
            if (CaptureWindow* closed = logic_.on_frame_done(frame)) caps_[size_t(closed->id)]->t_closed = now_s();
            last_frame = frame;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (CaptureRecord* rec : caps_) {
                if (rec->fully_held) continue;
                const int64_t b_end = rec->window->end / fpb_;
                if (seq >= rec->first_bucket && seq <= b_end && rec->held_hi < seq) {
                    s.holds++;
                    rec->held_hi = seq;
                }
                if (rec->window->closed && rec->held_hi >= b_end) rec->fully_held = true;
            }
            s.decided = true;
            decided_ = seq + 1;
            br.t_decided = now_s();
            buckets_.push_back(br);
        }
        cv_.notify_all();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (CaptureWindow* w = logic_.open()) {
            CaptureRecord* rec = caps_[size_t(w->id)];
            if (w->end > last_frame) {
                w->end = last_frame;
                rec->end_truncated = true;
            }
            w->closed = true;
            rec->t_closed = now_s();
            if (rec->held_hi >= w->end / fpb_) rec->fully_held = true;
        }
        decisions_done_ = true;
    }
    cv_.notify_all();
}

// ---------------------------------------------------------------------------
// Copy thread: ring slots -> pinned staging chunks, then release the holds.

int Recorder::take_chunk() {
    std::unique_lock<std::mutex> lk(mu_);
    if (free_chunks_.empty()) {
        staging_waits_++;
        const double t0 = now_s();
        cv_.wait(lk, [&] { return !free_chunks_.empty(); });
        staging_wait_s_ += now_s() - t0;
    }
    const int c = free_chunks_.front();
    free_chunks_.pop_front();
    return c;
}

void Recorder::give_chunk(int chunk) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        free_chunks_.push_back(chunk);
    }
    cv_.notify_all();
}

void Recorder::snapshot(CaptureRecord* rec, int64_t /*unused*/) {
    // Spectra and projections for [first trigger - spectra_pre, end] from the host result ring.
    const CaptureWindow* w = rec->window;
    const int64_t RB = opt_.result_ring_buckets, margin = 8;
    int64_t sub;
    {
        std::lock_guard<std::mutex> lk(mu_);
        sub = submitted_;
    }
    int64_t start = std::max<int64_t>(0, w->triggers.front().frame - plan_.spectra_pre_frames);
    start = std::max(start, std::max<int64_t>(0, sub - RB + margin) * fpb_);
    const int64_t end = w->end;
    const int64_t n = end - start + 1;
    rec->spectra.resize(size_t(n) * S_);
    rec->proj.resize(size_t(n) * K_);
    for (int64_t f = start; f <= end; ++f) {
        const size_t rb = size_t((f / fpb_) % RB), i = size_t(f % fpb_);
        memcpy(&rec->spectra[size_t(f - start) * S_], h_spectra_ + (rb * fpb_ + i) * S_, sizeof(float) * S_);
        memcpy(&rec->proj[size_t(f - start) * K_], h_proj_ + (rb * fpb_ + i) * K_, sizeof(double) * K_);
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        sub = submitted_;
    }
    const int64_t first_safe = std::max<int64_t>(0, sub - RB + 1) * fpb_;  // buckets overwritten meanwhile
    if (first_safe > start) {
        const int64_t drop = std::min(first_safe - start, n);
        rec->spectra.erase(rec->spectra.begin(), rec->spectra.begin() + drop * S_);
        rec->proj.erase(rec->proj.begin(), rec->proj.begin() + drop * K_);
        start += drop;
    }
    rec->spec_start = start;
    rec->spec_end = end;
    rec->snapshot_ready = true;
}

void Recorder::copy_loop() {
    const bool writing = !opt_.capture_dir.empty();
    size_t next = 0;
    for (;;) {
        CaptureRecord* rec = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return next < caps_.size() || decisions_done_; });
            if (next >= caps_.size()) break;
            rec = caps_[next++];
        }
        CaptureWindow* w = rec->window;
        for (int64_t b = w->start / fpb_;; ++b) {
            int64_t f0 = 0, f1 = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] {
                    const bool past_end = w->closed && b > w->end / fpb_;
                    const bool ready = rec->held_hi >= b && (w->closed || w->end >= (b + 1) * fpb_ - 1);
                    return past_end || ready;
                });
                if (w->closed && b > w->end / fpb_) break;
                f0 = std::max(w->start, b * fpb_);
                f1 = std::min(w->end, b * fpb_ + slot(b).nframes - 1);
            }
            const int chunk = take_chunk();
            const size_t nbytes = size_t(f1 - f0 + 1) * plan_.frame_bytes();
            // A copy engine runs one copy at a time: a whole-bucket copy (~5 ms over PCIe 3.0 x8) would hold
            // up the next bucket's result copy on compute_stream_ that long. Copy in pieces, one at a time.
            const int64_t piece = opt_.copy_piece_frames > 0 ? opt_.copy_piece_frames : f1 - f0 + 1;
            for (int64_t p0 = f0; p0 <= f1; p0 += piece) {
                const int64_t n = std::min(piece, f1 - p0 + 1);
                CUDA_OK(cudaMemcpyAsync(staging_[size_t(chunk)] + size_t(p0 - f0) * plan_.frame_pixels(),
                                        slot_ptr(b) + size_t(p0 - b * fpb_) * plan_.frame_pixels(),
                                        size_t(n) * plan_.frame_bytes(), cudaMemcpyDeviceToHost, capture_stream_));
                CUDA_OK(cudaStreamSynchronize(capture_stream_));
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                slot(b).holds--;
                rec->bytes_copied += int64_t(nbytes);
                if (writing) write_queue_.push_back({rec, chunk, nbytes});
            }
            if (!writing) give_chunk(chunk);
            cv_.notify_all();
        }
        rec->t_copied = now_s();
        snapshot(rec, 0);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (writing) write_queue_.push_back({rec, -1, 0});
        }
        cv_.notify_all();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        copies_done_ = true;
    }
    cv_.notify_all();
}

// ---------------------------------------------------------------------------
// Writer thread: staging chunks -> capture files, then the sidecar.

void Recorder::write_loop() {
    char name[64];
    for (;;) {
        WriteItem item{};
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return !write_queue_.empty() || copies_done_; });
            if (write_queue_.empty()) break;
            item = write_queue_.front();
            write_queue_.pop_front();
        }
        CaptureRecord* rec = item.cap;
        const int id = rec->window->id;
        if (item.chunk >= 0) {
            if (!rec->file) {
                snprintf(name, sizeof name, "/capture_%03d.u16", id);
                rec->file = fopen((opt_.capture_dir + name).c_str(), "wb");
                if (!rec->file) throw std::runtime_error("cannot open capture file");
            }
            if (fwrite(staging_[size_t(item.chunk)], 1, item.bytes, rec->file) != item.bytes)
                throw std::runtime_error("short write");
            rec->bytes_written += int64_t(item.bytes);
            give_chunk(item.chunk);
            continue;
        }
        if (rec->file) {
            fflush(rec->file);
            fdatasync(fileno(rec->file));
            fclose(rec->file);
            rec->file = nullptr;
        }
        snprintf(name, sizeof name, "/capture_%03d_spectra.f32", id);
        if (FILE* f = fopen((opt_.capture_dir + name).c_str(), "wb")) {
            fwrite(rec->spectra.data(), sizeof(float), rec->spectra.size(), f);
            fclose(f);
        }
        snprintf(name, sizeof name, "/capture_%03d_proj.f64", id);
        if (FILE* f = fopen((opt_.capture_dir + name).c_str(), "wb")) {
            fwrite(rec->proj.data(), sizeof(double), rec->proj.size(), f);
            fclose(f);
        }
        rec->t_written = now_s();
        snprintf(name, sizeof name, "/capture_%03d.json", id);
        if (FILE* f = fopen((opt_.capture_dir + name).c_str(), "w")) {
            const std::string js = capture_json(*rec);
            fwrite(js.data(), 1, js.size(), f);
            fclose(f);
        }
    }
}

void Recorder::finish() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (finishing_ && !decision_thread_.joinable()) return;
        finishing_ = true;
    }
    cv_.notify_all();
    if (decision_thread_.joinable()) decision_thread_.join();
    if (copy_thread_.joinable()) copy_thread_.join();
    if (write_thread_.joinable()) write_thread_.join();
    for (auto*& f : dump_)
        if (f) {
            fclose(f);
            f = nullptr;
        }
    auto write_text = [](const std::string& path, const std::string& text) {
        if (FILE* f = fopen(path.c_str(), "w")) {
            fwrite(text.data(), 1, text.size(), f);
            fclose(f);
        }
    };
    std::string tj = "[\n", cj = "[\n", uj = "[\n", sj = "[\n";
    for (size_t i = 0; i < triggers_.size(); ++i) tj += (i ? ",\n " : " ") + trigger_json(triggers_[i]);
    for (size_t i = 0; i < caps_.size(); ++i) cj += (i ? ",\n " : " ") + capture_json(*caps_[i]);
    for (size_t i = 0; i < tunings_.size(); ++i) uj += (i ? ",\n " : " ") + tuning_json(tunings_[i]);
    for (size_t i = 0; i < signals_.size(); ++i) sj += (i ? ",\n " : " ") + signal_json(signals_[i]);
    tj += "\n]\n";
    cj += "\n]\n";
    uj += "\n]\n";
    sj += "\n]\n";
    for (const std::string& dir : {opt_.dump_dir, opt_.capture_dir})
        if (!dir.empty()) {
            write_text(dir + "/triggers.json", tj);
            write_text(dir + "/captures.json", cj);
            write_text(dir + "/tunings.json", uj);
            write_text(dir + "/signals.json", sj);
        }
}

std::string Recorder::statistic_name(int index) const {
    return index < 0 ? std::string("periodic") : plan_.statistics[size_t(index)].name;
}

std::string Recorder::tuning_json(const Tuning& t) const {
    const Statistic& st = plan_.statistics[size_t(t.statistic)];
    std::ostringstream o;
    o << "{\"frame\": " << t.frame << ", \"statistic\": \"" << st.name << "\", \"change\": " << num(st.change)
      << ", \"k\": " << num(t.k) << ", \"h\": " << num(t.h) << ", \"k_down\": " << num(t.k_down)
      << ", \"h_down\": " << num(t.h_down) << ", \"mu\": " << num(t.mu) << ", \"sigma\": " << num(t.sigma)
      << ", \"ref\": " << num(t.ref) << ", \"frames_per_sample\": " << st.m
      << ", \"delay_frames\": " << num(t.delay_frames) << "}";
    return o.str();
}

std::string Recorder::signal_json(const Signal& sg) const {
    const Event& e = sg.e;
    const Statistic& st = plan_.statistics[size_t(e.stat)];
    std::ostringstream o;
    o << "{\"frame\": " << e.frame << ", \"statistic\": \"" << st.name << "\", \"class\": \"" << st.cls
      << "\", \"rule\": \"" << rule_name(e.rule) << "\", \"direction\": " << e.direction
      << ", \"onset_estimate\": " << e.onset << ", \"z\": " << num(e.z) << ", \"g\": " << num(e.g)
      << ", \"baseline\": " << num(e.baseline) << ", \"sigma\": " << num(e.sigma) << ", \"value\": " << num(e.value)
      << ", \"k\": " << num(e.k) << ", \"h\": " << num(e.h) << ", \"disposition\": \""
      << disposition_name(sg.disposition) << "\"}";
    return o.str();
}

std::string Recorder::trigger_json(const Trigger& t) const {
    std::ostringstream o;
    o << "{\"frame\": " << t.frame << ", \"statistic\": \"" << statistic_name(t.statistic) << "\", \"class\": \""
      << (t.statistic < 0 ? std::string("periodic") : plan_.statistics[size_t(t.statistic)].cls)
      << "\", \"rule\": \"" << rule_name(t.rule) << "\", \"direction\": " << t.direction
      << ", \"onset_estimate\": " << t.onset_estimate << ", \"z\": " << num(t.z) << ", \"g\": " << num(t.g)
      << ", \"baseline\": " << num(t.baseline) << ", \"sigma\": " << num(t.sigma) << ", \"value\": " << num(t.value)
      << ", \"k\": " << num(t.k) << ", \"h\": " << num(t.h);
    if (t.coincidence >= 0) o << ", \"coincidence\": \"" << plan_.coincidences[size_t(t.coincidence)].name << "\"";
    o << ", \"capture\": " << t.capture << ", \"held\": " << (t.held ? "true" : "false") << "}";
    return o.str();
}

std::string Recorder::capture_json(const CaptureRecord& c) const {
    const CaptureWindow* w = c.window;
    std::ostringstream o;
    o << "{\"index\": " << w->id << ", \"start\": " << w->start << ", \"end\": " << w->end
      << ", \"frames\": " << (w->end - w->start + 1) << ", \"height\": " << plan_.height
      << ", \"width\": " << plan_.width << ", \"dtype\": \"uint16\", \"truncated_start\": "
      << (w->truncated ? "true" : "false") << ", \"end_truncated\": " << (c.end_truncated ? "true" : "false")
      << ", \"spectra_start\": " << c.spec_start << ", \"spectra_end\": " << c.spec_end
      << ", \"columns\": " << S_ << ", \"projections\": " << K_ << ", \"bytes_copied\": " << c.bytes_copied
      << ", \"bytes_written\": " << c.bytes_written << ", \"t_opened\": " << num(c.t_opened)
      << ", \"t_closed\": " << num(c.t_closed) << ", \"t_copied\": " << num(c.t_copied)
      << ", \"t_written\": " << num(c.t_written) << ", \"triggers\": [";
    for (size_t i = 0; i < w->triggers.size(); ++i) o << (i ? ", " : "") << trigger_json(w->triggers[i]);
    o << "]}";
    return o.str();
}

}  // namespace lookback
