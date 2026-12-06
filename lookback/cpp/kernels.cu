// GPU reduction kernels for the look-back recorder. See kernels.cuh.
//
// Arithmetic follows lookback_py/reduce_ref.py exactly up to the stitched
// spectrum (same float32 operations, same float64 summation orders), so the
// spectra are bit-identical. Build with -fmad=false so that no multiply-add is
// fused (the reference rounds every product).
#include "kernels.cuh"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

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

GeomParams make_params(const Plan& p) {
    GeomParams g{};
    g.H = p.height;
    g.W = p.width;
    g.half_rows = p.half_rows;
    g.zw = p.zlp_width;
    g.lanes = p.zlp_lanes;
    g.lw = p.zlp_lane_width;
    g.zg = p.zlp_group_columns;
    g.cg = p.core_group_columns;
    g.r0 = p.imaging_top[0];
    g.r1 = p.imaging_bottom[1];
    g.blr0[0] = p.blr_top[0];
    g.blr1[0] = p.blr_top[1];
    g.blr0[1] = p.blr_bottom[0];
    g.blr1[1] = p.blr_bottom[1];
    g.thr = float(p.core_threshold_adu);
    g.cap = float(p.core_cap_adu);
    g.xthr = float(p.xray_sum3x3_threshold_adu);
    g.zthr = float(p.zlp_threshold_adu);
    g.veto_r = p.xray_veto_radius;
    g.scale_core = double(float(p.adu_per_electron_core));
    g.scale_zlp = double(float(p.adu_per_electron_zlp));
    g.S = p.columns;
    g.disp = p.dispersion_eV;
    g.zlp_col = p.zlp_column;
    g.K = int(p.projections.size());
    for (int k = 0; k < g.K; ++k) {
        g.lo[k] = p.projections[k].lo;
        g.hi[k] = p.projections[k].hi;
        g.energy[k] = p.projections[k].energy ? 1 : 0;
        g.align[k] = p.projections[k].align ? 1 : 0;
    }
    g.align_num = p.align_num;
    g.align_den = p.align_den;
    g.min_den = p.min_denominator;
    if (g.r1 - g.r0 > kMaxImagingRows || g.S > kMaxColumns) throw std::runtime_error("frame too large for kernels");
    return g;
}

void Scratch::allocate(const Plan& plan, int frames, int capacity) {
    max_frames = frames;
    hot_capacity = capacity;
    CUDA_OK(cudaMalloc(&hot_list, sizeof(int) * size_t(capacity)));
    CUDA_OK(cudaMalloc(&hot_counts, sizeof(int) * size_t(1 + frames)));
    CUDA_OK(cudaMalloc(&colsum, sizeof(float) * size_t(frames) * size_t(plan.width)));
}

void Scratch::release() {
    cudaFree(hot_list);
    cudaFree(hot_counts);
    cudaFree(colsum);
    hot_list = hot_counts = nullptr;
    colsum = nullptr;
}

void DeviceConsts::upload(const Plan& plan) {
    CUDA_OK(cudaMalloc(&pedestal, sizeof(float) * plan.pedestal.size()));
    CUDA_OK(cudaMemcpy(pedestal, plan.pedestal.data(), sizeof(float) * plan.pedestal.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&row_weight, sizeof(float) * plan.row_weight.size()));
    CUDA_OK(cudaMemcpy(row_weight, plan.row_weight.data(), sizeof(float) * plan.row_weight.size(),
                       cudaMemcpyHostToDevice));
}

void DeviceConsts::release() {
    cudaFree(pedestal);
    cudaFree(row_weight);
    pedestal = row_weight = nullptr;
}

// ---------------------------------------------------------------------------
// 1. X-ray hot pixels: 3x3 sum of (raw - dark) over the core imaging block.

constexpr int HX = 32, HY = 8;

__global__ void xray_hot_kernel(const uint16_t* __restrict__ frames, const float* __restrict__ ped, GeomParams g,
                                int* __restrict__ hot_list, int hot_capacity, int* __restrict__ hot_counts) {
    const int f = blockIdx.z;
    const int nrows = g.r1 - g.r0;
    const int ncore = g.W - g.zw;
    const int cx0 = blockIdx.x * HX;  // core-relative column of the tile
    const int ry0 = blockIdx.y * HY;  // imaging-relative row of the tile
    __shared__ float tile[HY + 2][HX + 2];
    const uint16_t* fr = frames + size_t(f) * size_t(g.H) * size_t(g.W);
    for (int i = threadIdx.y * HX + threadIdx.x; i < (HY + 2) * (HX + 2); i += HX * HY) {
        const int ty = i / (HX + 2), tx = i % (HX + 2);
        const int rr = ry0 + ty - 1, cc = cx0 + tx - 1;
        float v = 0.0f;
        if (rr >= 0 && rr < nrows && cc >= 0 && cc < ncore) {
            const size_t idx = size_t(g.r0 + rr) * size_t(g.W) + size_t(g.zw + cc);
            v = float(fr[idx]) - ped[idx];
        }
        tile[ty][tx] = v;
    }
    __syncthreads();
    const int rr = ry0 + threadIdx.y, cc = cx0 + threadIdx.x;
    if (rr >= nrows || cc >= ncore) return;
    float s = 0.0f;
#pragma unroll
    for (int dr = 0; dr < 3; ++dr)
#pragma unroll
        for (int dc = 0; dc < 3; ++dc) s += tile[threadIdx.y + dr][threadIdx.x + dc];
    if (s > g.xthr) {
        const int slot = atomicAdd(&hot_counts[0], 1);
        atomicAdd(&hot_counts[1 + f], 1);
        if (slot < hot_capacity) hot_list[slot] = (f << 24) | (rr << 12) | cc;
    }
}

// ---------------------------------------------------------------------------
// 2. Column sums: one thread per raw column, rows summed sequentially in float64.

constexpr int CR = 128;  // columns per block

__global__ void column_reduce_kernel(const uint16_t* __restrict__ frames, const float* __restrict__ ped,
                                     const float* __restrict__ row_weight, GeomParams g,
                                     const int* __restrict__ hot_list, const int* __restrict__ hot_counts,
                                     int hot_capacity, float* __restrict__ colsum) {
    const int f = blockIdx.y;
    const int c0 = blockIdx.x * CR;
    const int t = threadIdx.x;
    const int c = c0 + t;
    const bool core = c0 >= g.zw;  // a block is entirely ZLP or entirely core (zw % 128 == 0)
    const int nrows = g.r1 - g.r0;
    const uint16_t* fr = frames + size_t(f) * size_t(g.H) * size_t(g.W);
    __shared__ double s_colmean[2][CR];
    __shared__ unsigned s_veto[kMaxImagingRows][CR / 32];

    // BLR: per column mean over the half's BLR rows (sequential float64).
    for (int h = 0; h < 2; ++h) {
        const int b0 = g.blr0[h], b1 = g.blr1[h];
        size_t idx = size_t(b0) * size_t(g.W) + size_t(c);
        double s = double(float(fr[idx]) - ped[idx]);
        for (int r = b0 + 1; r < b1; ++r) {
            idx = size_t(r) * size_t(g.W) + size_t(c);
            s += double(float(fr[idx]) - ped[idx]);
        }
        s_colmean[h][t] = s / double(b1 - b0);
    }
    if (core)
        for (int i = t; i < nrows * (CR / 32); i += CR) (&s_veto[0][0])[i] = 0u;
    __syncthreads();

    // Group mean (sequential float64 over the group's columns), rounded to float32.
    const int gc = core ? g.cg : g.zg;
    const int g0 = (t / gc) * gc;
    float blr[2];
    for (int h = 0; h < 2; ++h) {
        double acc = s_colmean[h][g0];
        for (int j = 1; j < gc; ++j) acc += s_colmean[h][g0 + j];
        blr[h] = float(acc / double(gc));
    }

    // X-ray veto boxes that touch this strip and frame.
    if (core) {
        const int n = min(hot_counts[0], hot_capacity);
        const int R = g.veto_r;
        const int ncore = g.W - g.zw;
        const int strip_lo = c0 - g.zw, strip_hi = strip_lo + CR - 1;  // core-relative columns
        for (int i = t; i < n; i += CR) {
            const int e = hot_list[i];
            if ((e >> 24) != f) continue;
            const int er = (e >> 12) & 0xfff, ec = e & 0xfff;
            const int lo = max(max(ec - R, 0), strip_lo), hi = min(min(ec + R, ncore - 1), strip_hi);
            if (lo > hi) continue;
            const int rlo = max(er - R, 0), rhi = min(er + R, nrows - 1);
            for (int rr = rlo; rr <= rhi; ++rr)
                for (int cc = lo; cc <= hi; ++cc) {
                    const int lc = cc - strip_lo;
                    atomicOr(&s_veto[rr][lc >> 5], 1u << (lc & 31));
                }
        }
    }
    __syncthreads();

    // Imaging rows: top half and bottom half sums, then top + bottom.
    double top = 0.0, bot = 0.0, drop = 0.0;
    const int word = t >> 5;
    const unsigned bit = 1u << (t & 31);
    for (int rr = 0; rr < nrows; ++rr) {
        const int r = g.r0 + rr;
        const size_t idx = size_t(r) * size_t(g.W) + size_t(c);
        const float x = float(fr[idx]) - ped[idx];
        const bool lower = r >= g.half_rows;
        const float v = x - blr[lower ? 1 : 0];
        double add;
        if (core) {
            if (s_veto[rr][word] & bit) {
                drop += double(row_weight[rr]);
                continue;
            }
            if (!(v > g.thr)) continue;
            add = double(fminf(v, g.cap));
        } else {
            if (g.zthr > 0.0f && !(v > g.zthr)) continue;  // measured data: an analog lane sum is mostly baseline noise
            add = double(v);
        }
        if (lower) bot += add;
        else top += add;
    }
    double total = top + bot;
    if (core) total = total / (1.0 - drop);
    colsum[size_t(f) * size_t(g.W) + size_t(c)] = float(total / (core ? g.scale_core : g.scale_zlp));
}

// ---------------------------------------------------------------------------
// 3. Stitch the four ZLP lanes + core columns; projections with ZLP alignment.

constexpr int SP_THREADS = 256;

__device__ __forceinline__ double window_weight(const GeomParams& g, int k, double center, double delta) {
    const double a = center - 0.5 * g.disp - delta;
    const double b = a + g.disp;
    double ov = fmax(fmin(b, g.hi[k]) - fmax(a, g.lo[k]), 0.0) / g.disp;
    if (g.energy[k]) ov = ov * (center - delta);
    return ov;
}

// Sums s_spec * weight for the projections with align == aligned; thread k < K
// writes the result for projection k into s_proj[k]. Each projection only
// visits the columns whose bin can overlap its (shifted) window.
__device__ void block_project(const float* s_spec, const GeomParams& g, int aligned, double delta,
                              double (*s_red)[kMaxProjections], double* s_proj) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const double d = aligned ? delta : 0.0;
    for (int k = 0; k < g.K; ++k) {
        if (g.align[k] != aligned) continue;
        const int s_lo = max(0, int(floor((g.lo[k] + d) / g.disp + g.zlp_col - 0.5)) - 1);
        const int s_hi = min(g.S - 1, int(ceil((g.hi[k] + d) / g.disp + g.zlp_col + 0.5)) + 1);
        double acc = 0.0;
        for (int s = s_lo + int(threadIdx.x); s <= s_hi; s += SP_THREADS) {
            const double center = (double(s) - g.zlp_col) * g.disp;
            acc += double(s_spec[s]) * window_weight(g, k, center, d);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) s_red[warp][k] = acc;
    }
    __syncthreads();
    if (int(threadIdx.x) < g.K && g.align[threadIdx.x] == aligned) {
        double x = 0.0;
        for (int w = 0; w < SP_THREADS / 32; ++w) x += s_red[w][threadIdx.x];
        s_proj[threadIdx.x] = x;
    }
    __syncthreads();
}

__global__ void stitch_project_kernel(const float* __restrict__ colsum, GeomParams g, float* __restrict__ spectra,
                                      double* __restrict__ proj, double* __restrict__ delta_out) {
    const int f = blockIdx.x;
    __shared__ float s_spec[kMaxColumns];
    __shared__ double s_red[SP_THREADS / 32][kMaxProjections];
    __shared__ double s_proj[kMaxProjections];
    const float* cs = colsum + size_t(f) * size_t(g.W);
    for (int s = threadIdx.x; s < g.S; s += SP_THREADS) {
        float v;
        if (s < g.lw) {
            v = 0.0f;
            for (int lane = 0; lane < g.lanes; ++lane) v += cs[lane * g.lw + s];
        } else {
            v = cs[g.zw + (s - g.lw)];
        }
        s_spec[s] = v;
        spectra[size_t(f) * size_t(g.S) + size_t(s)] = v;
    }
    __syncthreads();
    block_project(s_spec, g, 0, 0.0, s_red, s_proj);
    const double den = s_proj[g.align_den], num = s_proj[g.align_num];
    const double delta = den >= g.min_den ? num / (den == 0.0 ? 1.0 : den) : 0.0;
    block_project(s_spec, g, 1, delta, s_red, s_proj);
    if (threadIdx.x < g.K) proj[size_t(f) * size_t(g.K) + threadIdx.x] = s_proj[threadIdx.x];
    if (threadIdx.x == 0) delta_out[f] = delta;
}

// ---------------------------------------------------------------------------

void reduce_bucket(const GeomParams& g, const DeviceConsts& consts, Scratch& scratch, const uint16_t* d_frames,
                   int nframes, float* d_spectra, double* d_proj, double* d_delta, cudaStream_t stream) {
    if (nframes > scratch.max_frames || nframes > 127) throw std::runtime_error("bucket too large");
    CUDA_OK(cudaMemsetAsync(scratch.hot_counts, 0, sizeof(int) * size_t(1 + nframes), stream));
    const int nrows = g.r1 - g.r0, ncore = g.W - g.zw;
    dim3 hb(HX, HY), hg((ncore + HX - 1) / HX, (nrows + HY - 1) / HY, nframes);
    xray_hot_kernel<<<hg, hb, 0, stream>>>(d_frames, consts.pedestal, g, scratch.hot_list, scratch.hot_capacity,
                                           scratch.hot_counts);
    dim3 cg(g.W / CR, nframes);
    column_reduce_kernel<<<cg, CR, 0, stream>>>(d_frames, consts.pedestal, consts.row_weight, g, scratch.hot_list,
                                                scratch.hot_counts, scratch.hot_capacity, scratch.colsum);
    stitch_project_kernel<<<nframes, SP_THREADS, 0, stream>>>(scratch.colsum, g, d_spectra, d_proj, d_delta);
    CUDA_OK(cudaGetLastError());
}

// ---------------------------------------------------------------------------
// 4. Extra features: one thread per (frame, feature), columns summed sequentially in float64.

__global__ void extra_features_kernel(const float* __restrict__ spectra, const double* __restrict__ delta,
                                      const FeatureDesc* __restrict__ feats, const float* __restrict__ templates,
                                      int S, int n_extra, int nframes, double disp, double zlp_col,
                                      double* __restrict__ extra) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nframes * n_extra) return;
    const int f = idx / n_extra, j = idx % n_extra;
    const float* spec = spectra + size_t(f) * size_t(S);
    const double d = delta[f];
    const FeatureDesc ft = feats[j];
    double acc = 0.0;
    if (ft.type == 0) {
        // Flat window [lo, hi] shifted by the frame's ZLP offset; a column counts by its overlap.
        const int s_lo = max(0, int(floor((ft.lo + d) / disp + zlp_col - 0.5)) - 1);
        const int s_hi = min(S - 1, int(ceil((ft.hi + d) / disp + zlp_col + 0.5)) + 1);
        for (int s = s_lo; s <= s_hi; ++s) {
            const double a = (double(s) - zlp_col) * disp - 0.5 * disp - d;
            const double b = a + disp;
            acc += double(spec[s]) * (fmax(fmin(b, ft.hi) - fmax(a, ft.lo), 0.0) / disp);
        }
    } else {
        // Template weights read at the aligned column position s - d / disp (linear interpolation).
        const float* w = templates + size_t(ft.row) * size_t(S);
        const double shift = d / disp;
        const int s_lo = max(0, ft.c0 + int(floor(shift)) - 1);
        const int s_hi = min(S - 1, ft.c1 + int(ceil(shift)) + 1);
        for (int s = s_lo; s <= s_hi; ++s) {
            const double u = double(s) - shift;
            const double fl = floor(u);
            const int i0 = int(fl);
            const double fr = u - fl;
            const double w0 = (i0 >= 0 && i0 < S) ? double(w[i0]) : 0.0;
            const double w1 = (i0 + 1 >= 0 && i0 + 1 < S) ? double(w[i0 + 1]) : 0.0;
            acc += double(spec[s]) * ((1.0 - fr) * w0 + fr * w1);
        }
    }
    extra[size_t(f) * size_t(n_extra) + size_t(j)] = acc;
}

// ---------------------------------------------------------------------------
// 5. Trigger engine: one thread per statistic walks the bucket's frames in order (engine_core.h).

__global__ void engine_kernel(EngineConsts c, const StatParams* __restrict__ params, StatState* __restrict__ state,
                              int n_stats, const double* __restrict__ proj, int K, const double* __restrict__ extra,
                              int n_extra, int nframes, long long frame0, Event* __restrict__ events,
                              int* __restrict__ count, int capacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_stats) return;
    const StatParams p = params[i];
    StatState s = state[i];
    Event ev[2];
    for (int f = 0; f < nframes; ++f) {
        const double num = p.num < K ? proj[size_t(f) * size_t(K) + size_t(p.num)]
                                     : extra[size_t(f) * size_t(n_extra) + size_t(p.num - K)];
        const double den = p.den < K ? proj[size_t(f) * size_t(K) + size_t(p.den)]
                                     : extra[size_t(f) * size_t(n_extra) + size_t(p.den - K)];
        const int n = stat_step(c, p, s, i, frame0 + f, num, den, ev);
        for (int j = 0; j < n; ++j) {
            const int slot = atomicAdd(count, 1);
            if (slot < capacity) events[slot] = ev[j];
        }
    }
    state[i] = s;
}

void TriggerDevice::allocate(const Plan& plan, int frames) {
    n_stats = int(plan.statistics.size());
    n_extra = int(plan.features.size());
    K = int(plan.projections.size());
    S = plan.columns;
    max_frames = frames;
    capacity = 2 * n_stats + 64;
    disp = plan.dispersion_eV;
    zlp_col = plan.zlp_column;
    consts = make_engine_consts(plan);
    bytes = 0;
    if (n_extra > 0) {
        std::vector<FeatureDesc> desc(static_cast<size_t>(n_extra));
        for (int j = 0; j < n_extra; ++j) {
            const Feature& ft = plan.features[size_t(j)];
            FeatureDesc& d = desc[size_t(j)];
            d.type = ft.type;
            d.row = ft.row;
            d.lo = ft.lo;
            d.hi = ft.hi;
            d.c0 = 0;
            d.c1 = -1;
            if (ft.type == 1) {
                const float* w = plan.templates.data() + size_t(ft.row) * size_t(S);
                d.c0 = S;
                for (int c = 0; c < S; ++c)
                    if (w[c] != 0.0f) {
                        d.c0 = std::min(d.c0, c);
                        d.c1 = c;
                    }
            }
        }
        CUDA_OK(cudaMalloc(&features, sizeof(FeatureDesc) * desc.size()));
        CUDA_OK(cudaMemcpy(features, desc.data(), sizeof(FeatureDesc) * desc.size(), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMalloc(&extra, sizeof(double) * size_t(frames) * size_t(n_extra)));
        bytes += sizeof(FeatureDesc) * desc.size() + sizeof(double) * size_t(frames) * size_t(n_extra);
        if (!plan.templates.empty()) {
            CUDA_OK(cudaMalloc(&templates, sizeof(float) * plan.templates.size()));
            CUDA_OK(cudaMemcpy(templates, plan.templates.data(), sizeof(float) * plan.templates.size(),
                               cudaMemcpyHostToDevice));
            bytes += sizeof(float) * plan.templates.size();
        }
    }
    if (n_stats > 0) {
        const std::vector<StatParams> host_params = make_stat_params(plan);
        const std::vector<StatState> host_state(static_cast<size_t>(n_stats));
        CUDA_OK(cudaMalloc(&params, sizeof(StatParams) * size_t(n_stats)));
        CUDA_OK(cudaMemcpy(params, host_params.data(), sizeof(StatParams) * size_t(n_stats), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMalloc(&state, sizeof(StatState) * size_t(n_stats)));
        CUDA_OK(cudaMemcpy(state, host_state.data(), sizeof(StatState) * size_t(n_stats), cudaMemcpyHostToDevice));
        bytes += (sizeof(StatParams) + sizeof(StatState)) * size_t(n_stats);
    }
    CUDA_OK(cudaMalloc(&events, sizeof(Event) * size_t(capacity)));
    CUDA_OK(cudaMalloc(&event_count, sizeof(int)));
    CUDA_OK(cudaMemset(event_count, 0, sizeof(int)));
    bytes += sizeof(Event) * size_t(capacity) + sizeof(int);
}

void TriggerDevice::release() {
    cudaFree(features);
    cudaFree(templates);
    cudaFree(params);
    cudaFree(state);
    cudaFree(extra);
    cudaFree(events);
    cudaFree(event_count);
    features = nullptr;
    templates = nullptr;
    params = nullptr;
    state = nullptr;
    extra = nullptr;
    events = nullptr;
    event_count = nullptr;
}

void extra_features(const TriggerDevice& t, const float* d_spectra, const double* d_delta, int nframes,
                    cudaStream_t stream) {
    if (t.n_extra == 0) return;
    if (nframes > t.max_frames) throw std::runtime_error("bucket too large");
    const int threads = 128, total = nframes * t.n_extra;
    extra_features_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
        d_spectra, d_delta, t.features, t.templates, t.S, t.n_extra, nframes, t.disp, t.zlp_col, t.extra);
    CUDA_OK(cudaGetLastError());
}

void engine_step(TriggerDevice& t, const double* d_proj, int nframes, int64_t frame0, cudaStream_t stream) {
    CUDA_OK(cudaMemsetAsync(t.event_count, 0, sizeof(int), stream));
    if (t.n_stats == 0) return;
    const int threads = 128;
    engine_kernel<<<(t.n_stats + threads - 1) / threads, threads, 0, stream>>>(
        t.consts, t.params, t.state, t.n_stats, d_proj, t.K, t.extra, t.n_extra, nframes,
        static_cast<long long>(frame0), t.events, t.event_count, t.capacity);
    CUDA_OK(cudaGetLastError());
}

}  // namespace lookback
