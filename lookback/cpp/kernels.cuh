// GPU reduction of one bucket of raw frames: X-ray veto, BLR, column sums,
// stitched spectra and trigger projections. Mirrors lookback_py/reduce_ref.py;
// spectra are bit-identical to the reference, projections agree to ~1e-15.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#include "lookback.h"

namespace lookback {

constexpr int kMaxProjections = 32;
constexpr int kMaxColumns = 4096;
constexpr int kMaxImagingRows = 1024;

struct GeomParams {
    int H, W, half_rows, zw, lanes, lw, zg, cg;
    int r0, r1;            // imaging rows [r0, r1)
    int blr0[2], blr1[2];  // BLR rows per half
    float thr, cap, xthr;  // core threshold, cap, X-ray 3x3 threshold (ADU, float32 as in NumPy)
    float zthr;            // ZLP-lane threshold (ADU); 0: the lane is summed as it is
    int veto_r;
    double scale_core, scale_zlp;  // ADU per electron (float32 values widened, as in NumPy)
    int S;
    double disp, zlp_col;
    int K;
    double lo[kMaxProjections], hi[kMaxProjections];
    int energy[kMaxProjections], align[kMaxProjections];
    int align_num, align_den;
    double min_den;
};

GeomParams make_params(const Plan& plan);

// Device scratch for one bucket in flight (the compute stream serialises buckets).
struct Scratch {
    int* hot_list = nullptr;    // packed (frame << 24 | imaging row << 12 | core column)
    int* hot_counts = nullptr;  // [1 + max frames]: total, then per frame
    float* colsum = nullptr;    // [max frames][W]
    int hot_capacity = 0;
    int max_frames = 0;
    void allocate(const Plan& plan, int max_frames, int hot_capacity);
    void release();
};

// Device-resident constants.
struct DeviceConsts {
    float* pedestal = nullptr;    // [H * W]
    float* row_weight = nullptr;  // [imaging rows]
    void upload(const Plan& plan);
    void release();
};

// Enqueue the reduction of nframes frames at d_frames on stream. Results go to
// device buffers d_spectra [nframes][S] float, d_proj [nframes][K] double,
// d_delta [nframes] double; hot pixel counts stay in scratch.hot_counts.
void reduce_bucket(const GeomParams& g, const DeviceConsts& consts, Scratch& scratch, const uint16_t* d_frames,
                   int nframes, float* d_spectra, double* d_proj, double* d_delta, cudaStream_t stream);

// ---------------------------------------------------------------------------
// Trigger on the GPU: the plan's extra features (scan bins, template scores) from the stitched spectra,
// and the trigger engine (engine_core.h), one thread per statistic.

struct FeatureDesc {
    int type;       // 0 bin, 1 template
    int row;        // template row
    int c0, c1;     // template: first and last column with a non-zero weight
    double lo, hi;  // bin window (eV)
};

struct TriggerDevice {
    int n_stats = 0, n_extra = 0, K = 0, S = 0, capacity = 0, max_frames = 0;
    double disp = 0, zlp_col = 0;
    EngineConsts consts;
    FeatureDesc* features = nullptr;  // [n_extra]
    float* templates = nullptr;       // [rows][S]
    StatParams* params = nullptr;     // [n_stats]
    StatState* state = nullptr;       // [n_stats], lives on the device for the whole run
    double* extra = nullptr;          // [max frames][n_extra]
    Event* events = nullptr;          // [capacity]: the fires and tunings of the bucket in flight
    int* event_count = nullptr;       // [1]: events the bucket produced (may exceed capacity)
    size_t bytes = 0;
    void allocate(const Plan& plan, int max_frames);
    void release();
};

// Enqueue the extra features of nframes spectra: t.extra [nframes][n_extra].
void extra_features(const TriggerDevice& t, const float* d_spectra, const double* d_delta, int nframes,
                    cudaStream_t stream);

// Enqueue the trigger engine over the bucket's frames (frame0 = index of its first frame): updates
// t.state and writes the bucket's events to t.events / t.event_count.
void engine_step(TriggerDevice& t, const double* d_proj, int nframes, int64_t frame0, cudaStream_t stream);

}  // namespace lookback
