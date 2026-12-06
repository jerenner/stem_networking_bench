// Triggered look-back recorder.
//
// Raw frames live in a device ring of bucket slots. Every bucket is reduced
// on the GPU (kernels.cu) as soon as it lands; its spectra and projections go
// to a much longer host ring. The trigger engine (engine_core.h) runs on the
// GPU right after the reduction, one thread per statistic, and only its fires
// come back; a decision thread applies the trigger logic and opens or extends
// capture windows. The ring slots a capture needs are held until a copy thread
// has moved them to pinned host memory, and a writer thread streams them to
// disk. The engine can also run on the host (options.engine), or on both with
// every bucket's events compared.
//
// Producer API (mirrors stem_aux_output's BurstWriter reserve/submit split):
//   uint16_t* dst = rec.acquire(seq, stream);  // ring slot for bucket seq (waits if it is still needed)
//   ... fill dst on `stream` (DAQIRI assembler / D2D copy / H2D copy) ...
//   rec.submit(seq, nframes, stream, t_due);   // reduction is ordered after the fill on `stream`
#pragma once

#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "kernels.cuh"
#include "lookback.h"

namespace lookback {

double now_s();  // steady clock, seconds since the first call

struct RecorderOptions {
    int ring_buckets = 64;          // device ring of raw buckets
    int result_ring_buckets = 512;  // host ring of spectra/projections (longer look-back)
    int staging_buckets = 32;       // pinned host chunks for capture copies
    int hot_capacity = 8192;        // X-ray hot pixels per bucket
    int max_inflight = 8;           // buckets the producer may run ahead of the decision thread;
                                    // look-back depth = (ring_buckets - max_inflight) buckets
    int copy_piece_frames = 1;      // capture D2H copies are issued this many frames at a time, so the
                                    // per-bucket result copies (same copy engine) never queue behind a
                                    // whole 31 MB bucket; 0 = one copy per bucket
    std::string capture_dir;        // empty: captures are copied to host memory but not written
    std::string dump_dir;           // per-frame results for validation (empty: none)
    bool dump_spectra = true;       // false: dump projections, alignment and X-ray counts only (88 B/frame)
    bool dump_extra = true;         // also dump the plan's extra features (scan bins, templates), 8 B each per frame
    std::string engine = "gpu";     // where the trigger engine runs: "gpu", "host", or "both" (GPU decides,
                                    // the host engine runs too and every difference is counted)
};

struct BucketRecord {
    int64_t seq = 0;
    double t_due = 0;       // when the bucket's last frame was due (s)
    double t_submit = 0;    // submit() returned
    double t_seen = 0;      // decision thread saw the results on the host
    double t_decided = 0;   // decision thread finished the bucket
    float fill_ms = 0;      // fill of the slot (copy), GPU events
    float gpu_ms = 0;       // fill complete -> results on host (queue + kernels + result copy)
    float reduce_ms = 0;    // of that: queue + reduction kernels
    float trigger_ms = 0;   // of that: extra features + trigger engine kernels
    float engine_host_ms = 0;  // host trigger engine (engine "host" or "both")
    int events = 0;         // fires and tunings in the bucket
    double wait_s = 0;      // acquire() waited for the slot
    int hot = 0;            // X-ray hot pixels in the bucket
};

struct CaptureRecord {
    CaptureWindow* window = nullptr;
    int64_t first_bucket = 0;
    int64_t held_hi = -1;     // highest bucket held for this capture
    bool fully_held = false;
    bool snapshot_ready = false;
    bool end_truncated = false;
    int64_t spec_start = 0, spec_end = -1;
    std::vector<float> spectra;  // [spec frames][columns]
    std::vector<double> proj;    // [spec frames][K]
    double t_opened = 0, t_closed = 0, t_copied = 0, t_written = 0;
    int64_t bytes_copied = 0, bytes_written = 0;
    FILE* file = nullptr;
};

class Recorder {
public:
    Recorder(const Plan& plan, const RecorderOptions& opt);
    ~Recorder();
    Recorder(const Recorder&) = delete;
    Recorder& operator=(const Recorder&) = delete;

    uint16_t* acquire(int64_t seq, cudaStream_t stream);
    void submit(int64_t seq, int nframes, cudaStream_t stream, double t_due);
    void finish();  // process everything submitted, close and flush captures, join threads

    const std::vector<BucketRecord>& buckets() const { return buckets_; }
    const std::vector<CaptureRecord*>& captures() const { return caps_; }
    const std::vector<Trigger>& triggers() const { return triggers_; }
    const std::vector<Tuning>& tunings() const { return tunings_; }  // valid after finish()
    const std::vector<Signal>& signals() const { return signals_; }  // every fire and what the logic did with it
    int64_t engine_mismatches() const { return engine_mismatches_; }  // engine "both": events that differed
    int64_t event_overflows() const { return event_overflows_; }
    const std::string& engine_mode() const { return opt_.engine; }
    const Plan& plan() const { return plan_; }
    int64_t staging_waits() const { return staging_waits_; }
    double staging_wait_s() const { return staging_wait_s_; }
    int64_t hot_overflows() const { return hot_overflows_; }
    size_t device_bytes() const { return device_bytes_; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    std::string capture_json(const CaptureRecord& c) const;
    std::string trigger_json(const Trigger& t) const;
    std::string tuning_json(const Tuning& t) const;
    std::string signal_json(const Signal& s) const;
    std::string statistic_name(int index) const;

private:
    struct Slot {
        int64_t seq = -1;
        int nframes = 0;
        int holds = 0;
        bool decided = true;
        bool submitted = false;
        double t_due = 0, t_submit = 0, wait_s = 0;
        cudaEvent_t ev_issue = nullptr, ev_fill = nullptr, ev_reduced = nullptr, ev_trigger = nullptr, ev_done = nullptr;
    };
    struct WriteItem {
        CaptureRecord* cap;
        int chunk;  // -1: capture complete
        size_t bytes;
    };

    Slot& slot(int64_t seq) { return slots_[size_t(seq % opt_.ring_buckets)]; }
    uint16_t* slot_ptr(int64_t seq) const {
        return d_ring_ + size_t(seq % opt_.ring_buckets) * size_t(fpb_) * plan_.frame_pixels();
    }
    void decision_loop();
    void copy_loop();
    void write_loop();
    void hold_for_new_capture(CaptureRecord* rec, int64_t seq);  // mu_ held
    void snapshot(CaptureRecord* rec, int64_t seq);              // decision thread
    int take_chunk();
    void give_chunk(int chunk);

    const Plan& plan_;
    RecorderOptions opt_;
    GeomParams g_;
    DeviceConsts consts_;
    Scratch scratch_;
    TriggerDevice trig_;
    int fpb_;
    int K_, S_, E_;
    bool use_gpu_ = true, use_host_ = false;
    uint16_t* d_ring_ = nullptr;
    float* d_spectra_ = nullptr;
    double* d_proj_ = nullptr;
    double* d_delta_ = nullptr;
    float* h_spectra_ = nullptr;  // [result ring buckets][fpb][S]
    double* h_proj_ = nullptr;    // [.. ][fpb][K]
    double* h_delta_ = nullptr;   // [.. ][fpb]
    int* h_hot_ = nullptr;        // [.. ][1 + fpb]
    double* h_extra_ = nullptr;   // [.. ][fpb][E]
    Event* h_events_ = nullptr;   // [.. ][event capacity]
    int* h_event_count_ = nullptr;  // [.. ]
    std::vector<uint16_t*> staging_;
    std::deque<int> free_chunks_;
    cudaStream_t compute_stream_ = nullptr, capture_stream_ = nullptr;
    std::vector<Slot> slots_;
    size_t device_bytes_ = 0, pinned_bytes_ = 0;

    std::mutex mu_;
    std::condition_variable cv_;
    bool finishing_ = false, decisions_done_ = false, copies_done_ = false;
    int64_t submitted_ = 0;        // buckets submitted
    int64_t decided_ = 0;          // buckets decided
    int64_t latest_acquired_ = -1;
    std::deque<WriteItem> write_queue_;

    Engine engine_;
    TriggerLogic tlogic_;
    CaptureLogic logic_;
    std::vector<Tuning> tunings_;
    std::vector<Signal> signals_;
    int64_t engine_mismatches_ = 0, event_overflows_ = 0;
    std::vector<CaptureRecord*> caps_;
    std::vector<Trigger> triggers_;
    std::vector<BucketRecord> buckets_;
    int64_t staging_waits_ = 0;
    double staging_wait_s_ = 0;
    int64_t hot_overflows_ = 0;
    FILE* dump_[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};

    std::thread decision_thread_, copy_thread_, write_thread_;
};

}  // namespace lookback
