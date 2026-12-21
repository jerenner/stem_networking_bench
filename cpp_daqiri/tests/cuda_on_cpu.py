# SPDX-License-Identifier: Apache-2.0
"""Build CUDA sources for the CPU so their logic can be tested without a GPU or the CUDA toolkit.

The sources are not copied by hand: every `kernel<<<blocks, threads, 0, stream>>>(args);` in the real
.cu file is rewritten into a loop over blocks and threads, and a small cuda_runtime.h stand-in maps
device memory to host memory. This checks results, not speed, and not whether nvcc accepts the code.
Kernels run one thread at a time, so races between GPU threads cannot show up here.
"""

from pathlib import Path
import re

RUNTIME = r'''
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#define __global__ static
#define __device__
#define __host__
#define __forceinline__ inline
using std::max;
using std::min;
using cudaStream_t = void*;
using cudaEvent_t = void*;
enum cudaError_t { cudaSuccess = 0, cudaErrorNotReady = 600 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost,
                      cudaMemcpyDeviceToDevice, cudaMemcpyDefault };
constexpr unsigned cudaEventDefault = 0, cudaEventBlockingSync = 1, cudaEventDisableTiming = 2;
struct CpuIndex { uint32_t x = 0, y = 0, z = 0; };
inline thread_local CpuIndex blockIdx, threadIdx, blockDim{256, 1, 1}, gridDim{1, 1, 1};
inline const char* cudaGetErrorString(cudaError_t) { return "cpu emulation"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
template <typename T> cudaError_t cudaMalloc(T** p, size_t n) {
  *p = static_cast<T*>(std::malloc(n ? n : 1)); return cudaSuccess; }
template <typename T> cudaError_t cudaMallocHost(T** p, size_t n) { return cudaMalloc(p, n); }
inline cudaError_t cudaFree(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaFreeHost(void* p) { std::free(p); return cudaSuccess; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) {
  std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpyAsync(void* d, const void* s, size_t n, cudaMemcpyKind, cudaStream_t = nullptr) {
  std::memcpy(d, s, n); return cudaSuccess; }
inline cudaError_t cudaMemcpy2DAsync(void* d, size_t dp, const void* s, size_t sp, size_t w, size_t h,
                                     cudaMemcpyKind, cudaStream_t = nullptr) {
  for (size_t i = 0; i < h; ++i) {
    std::memcpy(static_cast<char*>(d) + i * dp, static_cast<const char*>(s) + i * sp, w);
  }
  return cudaSuccess; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t = nullptr) {
  std::memset(p, v, n); return cudaSuccess; }
inline cudaError_t cudaStreamCreate(cudaStream_t* s) { *s = nullptr; return cudaSuccess; }
inline cudaError_t cudaStreamDestroy(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned) { *e = nullptr; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t = nullptr) { return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventQuery(cudaEvent_t) { return cudaSuccess; }
template <typename T> T atomicAdd(T* p, T v) { const T old = *p; *p += v; return old; }
inline int __popc(uint32_t v) { return __builtin_popcount(v); }
inline int __ffs(int v) { return __builtin_ffs(v); }
inline int __ffsll(long long v) { return __builtin_ffsll(v); }
inline float __logf(float v) { return std::log(v); }
inline float __expf(float v) { return std::exp(v); }
inline int __float2int_rn(float v) { return static_cast<int>(std::nearbyint(v)); }
template <typename F> void cpu_launch(uint32_t blocks, uint32_t threads, cudaStream_t, F kernel) {
  blockDim.x = threads;
  gridDim.x = blocks;
  for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x) {
    for (threadIdx.x = 0; threadIdx.x < threads; ++threadIdx.x) { kernel(); }
  }
}
'''

CUB = r'''
#pragma once
#include <cuda_runtime.h>
namespace cub {
struct DeviceScan {
  template <typename In, typename Out>
  static cudaError_t ExclusiveSum(void* temp, size_t& bytes, In in, Out out, int n, cudaStream_t = nullptr) {
    if (temp == nullptr) { bytes = 64; return cudaSuccess; }
    auto sum = in[0];
    sum = 0;
    for (int i = 0; i < n; ++i) { const auto value = in[i]; out[i] = sum; sum += value; }
    return cudaSuccess;
  }
};
}  // namespace cub
'''


def to_cpp(source: str) -> str:
    """Replace every kernel launch by a loop over blocks and threads."""
    out, at = [], 0
    for match in re.finditer(r"([A-Za-z_]\w*(?:<[^<>;]*>)?)\s*<<<([^;]*?)>>>\s*\(", source):
        launch = [part.strip() for part in match.group(2).split(",")] + ["0", "nullptr"]
        blocks, threads, stream = launch[0], launch[1], launch[3] if len(launch) > 5 else "nullptr"
        depth, end = 1, match.end()
        while depth:
            depth += (source[end] == "(") - (source[end] == ")")
            end += 1
        arguments = source[match.end():end - 1]
        out += [source[at:match.start()], f"cpu_launch({blocks}, {threads}, {stream}, [&] {{ {match.group(1)}({arguments}); }})"]
        at = end
    return "".join(out) + source[at:]


def write_shims(folder: Path) -> None:
    (folder / "cub").mkdir(parents=True, exist_ok=True)
    (folder / "cuda_runtime.h").write_text(RUNTIME)
    (folder / "cub" / "cub.cuh").write_text(CUB)
