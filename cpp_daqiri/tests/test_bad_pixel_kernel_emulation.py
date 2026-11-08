#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-emulate the ACTUAL bad-pixel filter / zero-flagged / extract kernel bodies of stem_kernels.cu (thread indexing only) and compare
them with the Python reference (scripts/bad_pixel_filter_ref.py): filtered samples, flag bits (replaced samples), reference-row regions,
zeroing of flagged float samples and the zero_bits path of the dark_subtracted extract kernel. No GPU needed; needs a C++17 compiler + numpy."""
import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMMON = HERE.parents[0] / "common"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from test_sample_kernels import kernel_body  # noqa: E402
import bad_pixel_filter_ref as ref  # noqa: E402

HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
struct Index { uint32_t x = 0; };
Index blockIdx, threadIdx, blockDim{64}, gridDim{1};
template <typename F> void launch(uint32_t blocks, F function) {
  gridDim.x = blocks;
  for (blockIdx.x = 0; blockIdx.x < blocks; ++blockIdx.x)
    for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x) function();
}
static void atomicAdd(unsigned long long* a, unsigned long long v) { *a += v; }
static void atomicOr(uint32_t* a, uint32_t v) { *a |= v; }
namespace stem {
// KERNELS
}
using namespace stem;
static std::vector<char> rd(const char* p, size_t n) {
  std::vector<char> b(n); FILE* f = fopen(p, "rb"); if (!f || fread(b.data(), 1, n, f) != n) { fprintf(stderr, "read %s\n", p); exit(2); } fclose(f); return b; }
static void wr(const char* p, const void* d, size_t n) { FILE* f = fopen(p, "wb"); fwrite(d, 1, n, f); fclose(f); }
int main(int argc, char** argv) {
  const char* dir = argv[1];
  uint32_t F = atoi(argv[2]), H = atoi(argv[3]), W = atoi(argv[4]), thr = atoi(argv[5]), radius = atoi(argv[6]), edge = atoi(argv[7]), refrows = atoi(argv[8]);
  uint64_t fp = (uint64_t)H * W, total = F * fp;
  char p[512];
  snprintf(p, sizeof p, "%s/x.bin", dir); auto xb = rd(p, total * 2);
  snprintf(p, sizeof p, "%s/cand.bin", dir); auto cb = rd(p, fp);
  snprintf(p, sizeof p, "%s/dark.bin", dir); auto db = rd(p, fp * 4);
  std::vector<int16_t> x(total); memcpy(x.data(), xb.data(), total * 2);
  std::vector<uint8_t> cand(fp); memcpy(cand.data(), cb.data(), fp);
  std::vector<float> dark(fp); memcpy(dark.data(), db.data(), fp * 4);
  std::vector<uint32_t> bits((total + 31) / 32, 0);
  unsigned long long replaced = 0;
  for (uint32_t phase = 0; phase < 3; ++phase) {
    uint32_t rows = H > phase ? (H - phase + 2) / 3 : 0;
    uint64_t pp = (uint64_t)rows * W; if (!pp) continue;
    uint32_t blocks = (uint32_t)((pp + 63) / 64);
    launch(blocks, [&] { stem_bad_pixel_filter_int16_kernel(x.data(), cand.data(), F, H, W, phase, thr, radius, edge, 0x7F, 0x7C, &replaced, refrows != 0, bits.data()); });
  }
  snprintf(p, sizeof p, "%s/y.bin", dir); wr(p, x.data(), total * 2);
  snprintf(p, sizeof p, "%s/bits.bin", dir); wr(p, bits.data(), bits.size() * 4);
  snprintf(p, sizeof p, "%s/replaced.bin", dir); wr(p, &replaced, 8);
  // zero kernel on a float image = x - dark
  std::vector<float> fl(total);
  for (uint64_t i = 0; i < total; ++i) fl[i] = (float)x[i] - dark[i % fp] + 0.5f;
  launch((uint32_t)((total + 63) / 64), [&] { stem_zero_flagged_float_kernel(fl.data(), bits.data(), total); });
  snprintf(p, sizeof p, "%s/zeroed.bin", dir); wr(p, fl.data(), total * 4);
  // extract kernel (dark subtracted, zero_bits) : representative frame 1 and sum
  std::vector<float> rep(fp), sum(fp);
  launch((uint32_t)((fp + 63) / 64), [&] { stem_extract_representative_and_sum_kernel<int16_t>(x.data(), dark.data(), rep.data(), sum.data(), F, (uint32_t)fp, W, 1, true, false, 2, -2.f, 1.f, nullptr, nullptr, bits.data()); });
  snprintf(p, sizeof p, "%s/rep.bin", dir); wr(p, rep.data(), fp * 4);
  snprintf(p, sizeof p, "%s/sum.bin", dir); wr(p, sum.data(), fp * 4);
  return 0;
}
'''


def run_case(tmp, exe, rng, F, H, W, thr, radius, edge, refrows, name):
    x = (rng.randn(F, H, W) * 6 + 100).astype(np.int16)
    # dots on pattern words (incl. negative), zeros (missing), strange values
    n = F * H * W // 8
    ff, rr, cc = rng.randint(0, F, n), rng.randint(0, H, n), rng.randint(0, W, n)
    x[ff, rr, cc] = (rng.randint(-3, 12, n) * 128 - 4).astype(np.int16)
    z = rng.randint(0, x.size, x.size // 50)
    x.reshape(-1)[z] = 0
    cand = (rng.rand(H, W) < 0.5).astype(np.uint8)
    dark = (rng.randn(H, W) * 3 + 100).astype(np.float32)
    d = Path(tmp) / name
    d.mkdir()
    x.tofile(d / "x.bin"); cand.tofile(d / "cand.bin"); dark.tofile(d / "dark.bin")
    subprocess.run([str(exe), str(d), str(F), str(H), str(W), str(thr), str(radius), str(edge), str(int(refrows))], check=True)
    y_ref, n_ref, flags = ref.filter_frames(x, cand, thr, radius, edge, filter_reference_rows=refrows, return_flags=True)
    y = np.fromfile(d / "y.bin", np.int16).reshape(F, H, W)
    assert (y == y_ref).all(), f"{name}: filtered samples differ ({int((y != y_ref).sum())})"
    assert int(np.fromfile(d / "replaced.bin", np.uint64)[0]) == n_ref, f"{name}: replaced count"
    assert n_ref > 100, f"{name}: test too weak ({n_ref} replaced)"
    words = np.fromfile(d / "bits.bin", np.uint32)
    bits = np.unpackbits(words.view(np.uint8), bitorder="little")[:flags.size].astype(bool).reshape(flags.shape)
    assert (bits == flags).all(), f"{name}: flag bits differ"
    zeroed = np.fromfile(d / "zeroed.bin", np.float32).reshape(F, H, W)
    expect = np.where(flags, np.float32(0), y.astype(np.float32) - dark[None] + np.float32(0.5))
    assert np.array_equal(zeroed, expect), f"{name}: zeroing differs"
    ds = np.where(flags, np.float32(0), y.astype(np.float32) - dark[None])
    assert np.array_equal(np.fromfile(d / "rep.bin", np.float32).reshape(H, W), ds[1]), f"{name}: extract representative"
    assert np.allclose(np.fromfile(d / "sum.bin", np.float32).reshape(H, W), ds.astype(np.float64).sum(0), atol=1e-2), f"{name}: extract sum"
    ref_rows = flags[:, :edge].sum() + flags[:, H - edge:].sum() if edge else 0
    assert (ref_rows > 0) == bool(refrows and edge), f"{name}: reference-row flags {ref_rows} (refrows={refrows})"
    print(f"ok {name}: replaced {n_ref}, reference-row flags {int(ref_rows)}")


def main():
    source = (COMMON / "stem_kernels.cu").read_text()
    names = ["stem_bad_pixel_filter_int16_kernel", "stem_zero_flagged_float_kernel", "stem_extract_representative_and_sum_kernel"]
    bodies = "\n".join(kernel_body(source, n) for n in names)
    with tempfile.TemporaryDirectory(prefix="bpk_") as tmp:
        (Path(tmp) / "test.cpp").write_text(HARNESS.replace("// KERNELS", bodies))
        exe = Path(tmp) / "test"
        cmd = shlex.split(os.environ.get("CXX", "c++")) + ["-std=c++17", "-O1", "-I", str(COMMON), str(Path(tmp) / "test.cpp"), "-o", str(exe)]
        subprocess.run(cmd, check=True)
        rng = np.random.RandomState(7)
        run_case(tmp, exe, rng, 5, 48, 40, 64, 2, 4, False, "imaging_only")
        run_case(tmp, exe, rng, 5, 48, 40, 64, 2, 4, True, "with_reference_rows")
        run_case(tmp, exe, rng, 4, 48, 40, 32, 4, 6, True, "thr32_radius4_edge6")
        run_case(tmp, exe, rng, 3, 24, 33, 64, 1, 0, True, "no_edge_rows")
    print("PASS bad-pixel kernel emulation")


if __name__ == "__main__":
    main()
